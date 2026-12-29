"""Rank registered capabilities without loading skill bodies or workspace files."""
from collections import Counter
from dataclasses import dataclass
from math import isfinite, log, sqrt
import re
from time import monotonic
import unicodedata


RRF_K = 60


def reciprocal_rank_fusion(channels, k=RRF_K):
    """One vote per positive signal, with equal scores sharing the same rank."""
    ranks = {}
    for channel, scores in channels.items():
        previous = None
        valid = [(key,score) for key,score in scores.items() if isfinite(score) and score>0]
        for position, (key, score) in enumerate(sorted(valid, key=lambda row: -row[1]), 1):
            if score != previous:
                rank = position
                previous = score
            ranks.setdefault(key, {})[channel] = rank
    return {key: {"rrf": sum(1 / (k + rank) for rank in votes.values()), "ranks": votes}
            for key, votes in ranks.items()}


def normalize(value):
    return unicodedata.normalize("NFKC", value).casefold()


def tokens(value):
    for word in re.findall(r"[a-z0-9]+|[㐀-鿿]+", normalize(value)):
        if word.isascii():
            yield word
        else:
            yield from word
            yield from (word[i:i+2] for i in range(len(word)-1))


@dataclass(frozen=True)
class Entry:
    key: str
    label: str
    description: str
    actions: tuple
    tools: tuple
    aliases: tuple = ()
    signature: str = ""

    @property
    def text(self):
        return " ".join((self.label, self.description, *self.tools, *self.aliases))


class CapabilityIndex:
    """Refresh from the current registry/version snapshot and cache only local descriptor vectors."""

    def __init__(self, agent):
        self.agent = agent
        self.entries = ()
        self.vectors = {}
        self.digest = None
        self.retry_after = 0

    def resolve_named(self,name):
        target = normalize(name.strip())
        keys = [skill["id"] for skill in self.agent.personal.index_metadata()
                if target in {skill["id"],normalize(skill["name"])}]
        return keys[0] if len(keys)==1 else None

    def refresh(self):
        skills, disabled = self.agent.skills, self.agent.disabled
        entries = []
        by_action = {}
        for action, skill in skills.items():
            tools = tuple(t for t in skill["tools"] if t not in disabled)
            if action in self.agent.disabled_skills or not tools:
                continue
            description = "；".join(self.agent.tools[name].explanation for name in tools)
            aliases = tuple(skill["keywords"])
            if action=="mcp":
                enabled = tuple(alias for _,_,alias in self.agent.connectors.available())
                if not enabled:
                    continue
                aliases += enabled[:16]
            entry = Entry(action, skill["name"], description, (action,), tools, aliases)
            entries.append(entry)
            by_action[action] = entry
        for skill in self.agent.personal.index_metadata():
            if not skill["enabled"]:
                continue
            actions = tuple(skill.get("workflow", {}).get("actions", []))
            if not actions or any(action not in by_action for action in actions):
                continue
            tools = tuple(dict.fromkeys(t for action in actions for t in by_action[action].tools))
            if set(skill.get("tools", ())) & disabled:
                continue
            entries.append(Entry(skill["id"], skill["name"], skill["description"], actions, tools,
                                 signature=skill.get("signature", "")))
        snapshot = tuple(entries)
        if snapshot != self.entries:
            self.entries = snapshot
            self.counts = [Counter(tokens(entry.text)) for entry in snapshot]
            self.lengths = [sum(count.values()) for count in self.counts]
            self.average_length = sum(self.lengths)/max(1,len(snapshot)) or 1
            self.frequency = Counter(term for count in self.counts for term in count)
            descriptors = {entry.text for entry in snapshot}
            self.vectors = {s: vector for s, vector in self.vectors.items() if s in descriptors}
        return self.entries

    def lexical(self, query, words, entry, index):
        count = self.counts[index]
        total = len(self.entries)
        norm = 1.5*(.25+.75*self.lengths[index]/self.average_length)
        bm25 = sum(
            log(1+(total-self.frequency[t]+.5)/(self.frequency[t]+.5))*count[t]*2.5/(count[t]+norm)
            for t in sorted(words & count.keys())
        )
        phrases = sum(1 for alias in {entry.label, *entry.aliases} if normalize(alias) in query)
        return bm25, phrases

    def search(self, prompt, required, hint, checkpoint, telemetry, sections=5, *,
               signature="", excluded=(), explain=None):
        entries = self.refresh()
        system = [entry for entry in entries if entry.key in self.agent.skills]
        if not system:
            return [], False
        query = normalize(prompt)
        words = set(tokens(query))
        stats = [self.lexical(query, words, entry, i) for i, entry in enumerate(entries)]
        similarities = {}
        if monotonic() >= self.retry_after:
            try:
                digest = self.agent.models.embedding_digest(checkpoint)
                if digest != self.digest:
                    self.vectors.clear()
                    self.digest = digest
                # Rank all metadata lexically. Bound per-turn vector work for a large personal library.
                personal = [(entry,score) for entry,score in zip(entries,stats,strict=True)
                            if entry.key not in self.agent.skills and entry.actions]
                personal.sort(key=lambda item:(item[0].signature==signature,item[1]),reverse=True)
                shortlist = system+[entry for entry,_ in personal[:12]]
                pending = list(dict.fromkeys(e.text for e in shortlist if e.text not in self.vectors))
                vector, *vectors = self.agent.models.embed([prompt[:1800]+" "+hint,*pending], checkpoint, telemetry)
                if not vector or any(len(v)!=len(vector) or not all(isfinite(n) for n in v)
                                     or not any(v) for v in [vector,*vectors]):
                    raise ValueError("Embedding 向量内容或维度无效")
                self.vectors.update(zip(pending, vectors, strict=True))
                if len(self.vectors)>128:
                    keep = {entry.text for entry in shortlist}
                    self.vectors = {s:v for s,v in self.vectors.items() if s in keep}
                length = sqrt(sum(x*x for x in vector))
                for entry in shortlist:
                    other = self.vectors[entry.text]
                    if len(other) != len(vector):
                        raise ValueError("Embedding 维度与缓存不一致")
                    denom = length*sqrt(sum(x*x for x in other))
                    similarities[entry.key] = sum(x*y for x,y in zip(other,vector))/denom if denom else 0
            except (ValueError, OSError, TypeError):
                self.vectors.clear()
                self.retry_after = monotonic()+45
                similarities.clear()
        blocked = set(excluded) - set(required)
        pool = [(e,bm,hits) for e,(bm,hits) in zip(entries,stats,strict=True)
                if len(e.actions)<=sections and not blocked.intersection(e.actions)]
        fused = reciprocal_rank_fusion({
            "keyword": {e.key:hits for e,_,hits in pool},
            "bm25": {e.key:bm for e,bm,_ in pool},
            "embedding": {e.key:similarities[e.key] for e,_,_ in pool if e.key in similarities},
        })
        if explain is not None:
            explain.update(fused)
        ranked = [(e,fused.get(e.key,{}).get("rrf",0)) for e,_,_ in pool]
        # Exact personal workflows and explicitly required actions remain hard constraints.
        ranked.sort(key=lambda row: (bool(signature) and row[0].signature==signature,row[1]),reverse=True)
        # Guarantee independently recognized stages without allowing a personal workflow
        # to consume the entire planner budget just because it ranked first.
        actions = list(a for a in dict.fromkeys(required) if any(e.key==a for e in entries))[:sections]
        for entry,_ in ranked:
            combined = list(dict.fromkeys(actions+list(entry.actions)))
            if len(combined)<=sections:
                actions = combined
            if len(actions)==sections:
                break
        candidates = [next(e for e in entries if e.key==a) for a in actions]
        personal = [e for e,_ in ranked if e.key not in self.agent.skills and
                    e.actions and set(e.actions)<=set(actions)]
        return [(candidate,False) for candidate in candidates]+[(e,True) for e in personal[:3]], bool(similarities)
