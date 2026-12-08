"""FinBuddy RAG step 2: retrieval (FAISS) + small local LLM + source check.

Everything runs on this computer; message text is not sent anywhere.

from rag import SafetyAssistant
bot = SafetyAssistant()
out = bot.explain(message, label='phishing', top_words=['verify', 'account'])
out = bot.ask('Someone asked me to pay with gift cards. Is that a scam?')
print(out['answer']); print(out['sources'])

Command line:
  python rag.py --message "Dear customer, verify your account ..." --label phishing
  python rag.py --ask "I sent money to a scammer, what now?"

Design (a 1.5B model on its own gave some wrong and unsafe advice, see README):
  - The LLM only drafts text from the retrieved sources. Every drafted sentence is checked
    against those sources with an NLI model; unsupported sentences are dropped, and the
    citation is added by code. If nothing survives, the closest source text is quoted instead.
  - explain() does not use the LLM: the reason and the advice are quoted word for word from the
    sources (retrieved within label-relevant passages).
  - So the LLM never sees a message, and instructions hidden in a message cannot reach it.
"""
from pathlib import Path
import argparse
import json
import math
import re
from collections import Counter

import faiss
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = Path(__file__).resolve().parent / 'data'
EMBEDDER = 'BAAI/bge-small-en-v1.5'
QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '
LLM = 'Qwen/Qwen2.5-1.5B-Instruct'
NLI = 'cross-encoder/nli-deberta-v3-small'
ENTAIL = 1               # column order of this NLI model: contradiction, entailment, neutral
TOP_K = 4
MIN_SCORE = 0.60         # bge scores run high; unrelated text is usually 0.3-0.6
MIN_ENTAIL = 0.80

NO_GUIDANCE = ("I could not find guidance on this in the safety documents. When in doubt, do not "
               "click links, send money or share personal details, and contact the organization "
               "through its official website or a number you already trust.")
DISCLAIMER = ("Automated prediction based on unverified training labels; it can be wrong. "
              "This is general safety information, not legal or financial advice.")
VERDICT = {
    'ham': 'The classifier did not detect a scam. This does not prove the message is safe.',
    'spam': 'The classifier marked this as spam (unwanted bulk message).',
    'phishing': 'The classifier marked this as phishing (an attempt to get your login or personal data).',
    'financial_scam': 'The classifier marked this as a financial scam (an attempt to get your money).',
}
VERDICT['scam'] = VERDICT['financial_scam']

# warning sign -> (pattern in the message, search query for the knowledge base)
SIGNS = {
    'pressure to act fast': (r'\burgent|immediately|within \d+ ?h|\basap\b|act now|right away|expire', 'scammers pressure you to act immediately'),
    'asks to verify or update an account': (r'(verif|validat|confirm|updat)\w*[^.]{0,40}(account|billing|payment|mailbox|password|information)', 'email asking to verify account information'),
    'account threatened': (r'suspend|locked|deactivat|limited|on hold|unusual activity', 'message claims a problem with your account'),
    'asks to click a link': (r'<URL>|https?://|click (here|below|on)', 'do not click links in unexpected messages'),
    'offer of a large sum': (r'million|inherit|next of kin|beneficiar|lottery|\bprize|winner', 'promise of inheritance, lottery or large sum of money from a stranger'),
    'money transfer': (r'transfer|remittance|\bwire|western union|bank account|\bfunds?\b', 'stranger asks you to send or transfer money'),
    'asks for secrecy': (r'confidential|secret|\bprivate\b|do not tell', 'scammers tell you to keep it secret'),
    'gift cards or crypto': (r'gift ?card|bitcoin|crypto', 'scammer demands payment by gift card or cryptocurrency'),
}
LABEL_QUERY = {
    'ham': 'warning signs of scams and how to stay safe',
    'spam': 'unexpected unwanted messages, how to recognize and report',
    'phishing': 'phishing message asking to click a link or verify account information',
    'financial_scam': 'scam promising a large sum of money and asking for money up front',
}
LABEL_QUERY['scam'] = LABEL_QUERY['financial_scam']

# "What to do": exact source sentences, as (part of the url, exact text). Checked at start-up.
_MONEY = [('en-2092', 'Never send money to someone you don’t know.'),
          ('en-2094', 'Never pay up front for a prize or offer.'),
          ('cfpb-imposter', 'Do not send money or share personal or financial information in response to unexpected contact.'),
          ('en-1777', 'Report the fraud or scam to the FTC at reportfraud.ftc.gov or FBI Internet Crimes Complaint Center at ic3.gov.')]
ACTIONS = {
    'ham': [('en-2094', 'Don’t click on links or scan QR codes from messages you don’t recognize or trust.'),
            ('en-2094', 'Don’t share numbers or passwords for accounts, credit cards, or Social Security.')],
    'spam': [('recognize-and-report-phishing', 'Don’t reply or click on any attachment or link, including any “unsubscribe” link.'),
             ('recognize-and-report-phishing', 'Delete the message.')],
    'phishing': [('recognize-and-report-phishing', 'Don’t reply or click on any attachment or link, including any “unsubscribe” link.'),
                 ('en-999', 'If you receive this type of email or text, you should immediately contact your bank or credit union (using a customer service number that you get from a different source than this email or phone number) and report it.'),
                 ('en-2094', 'Don’t share numbers or passwords for accounts, credit cards, or Social Security.'),
                 ('recognize-and-report-phishing', 'Delete the message.')],
    'financial_scam': _MONEY, 'scam': _MONEY,
}
# passages that may be quoted under "Why it can be risky": (part of the url, part of the heading)
_WHY_MONEY = [('en-2092', 'Lottery or prize'), ('en-2092', 'Money mule'), ('federalreserve', 'Common scams'),
              ('mycreditunion', 'Prizes'), ('tips-prevention/mail-fraud', 'Other Types'),
              ('en-2094', 'Slow down')]
WHY = {'spam': [('recognize-and-report-phishing', '')],
       'phishing': [('recognize-and-report-phishing', ''), ('en-999', ''), ('bank-impersonation', '')],
       'financial_scam': _WHY_MONEY, 'scam': _WHY_MONEY}
SYSTEM = ('You answer consumer safety questions using ONLY the numbered SOURCES. Stay very close to '
          'the wording of the SOURCES and add nothing else. Write short, complete sentences. '
          'Do not use lists, headings or citation numbers.')


def split_sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', text) if s.strip()]


STOP = set('a an the of to in on for and or is are was be i me my you your it this that they he she '
           'what how do does did can should with from at as by if someone them their we our'.split())


def words(text):
    return [re.sub(r'(ing|ed|s)$', '', w) for w in re.findall(r'[a-z0-9]+', text.lower())
            if w not in STOP]


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.docs = [Counter(words(t)) for t in texts]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.k1, self.b = k1, b

    def __call__(self, query):
        q = set(words(query))
        return [sum(self.idf.get(w, 0) * d[w] * (self.k1 + 1) /
                    (d[w] + self.k1 * (1 - self.b + self.b * n / self.avg)) for w in q if w in d)
                for d, n in zip(self.docs, self.len)]


class SafetyAssistant:
    def __init__(self):
        self.chunks = json.loads((DATA / 'kb_chunks.json').read_text('utf-8'))
        self.index = faiss.read_index(str(DATA / 'kb.faiss'))
        self.bm25 = BM25([f"{c['title']} {c['heading']} {c['text']}" for c in self.chunks])
        self.why_pool = {lab: {c['id'] for c in self.chunks if any(
            u in c['url'] and h.lower() in c['heading'].lower() for u, h in items)}
            for lab, items in WHY.items()}
        self.embedder = SentenceTransformer(EMBEDDER, device='cpu')   # keep the GPU for the LLM
        self.nli = CrossEncoder(NLI, device='cpu')
        self.actions = {lab: [self._quote(u, t) for u, t in items] for lab, items in ACTIONS.items()}
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.tok = AutoTokenizer.from_pretrained(LLM)
        self.llm = AutoModelForCausalLM.from_pretrained(
            LLM, dtype=torch.float16 if self.device == 'cuda' else torch.float32
        ).to(self.device).eval()

    def _quote(self, url_part, text):
        for c in self.chunks:
            if url_part in c['url'] and text in c['text']:
                return {'text': text, 'chunk': c}
        raise ValueError(f'quoted advice not found in the knowledge base ({url_part}): {text}')

    def _dense(self, query):
        emb = self.embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True)
        scores, ids = self.index.search(emb, len(self.chunks))
        return {int(i): float(s) for i, s in zip(ids[0], scores[0])}

    def retrieve(self, query, k=TOP_K, pool=None):
        """Embedding + keyword (BM25) search, merged by reciprocal rank; max 2 chunks per page.
        Returns [] when even the best embedding score is below MIN_SCORE (off-topic)."""
        dense = self._dense(query)
        ids = [i for i in dense if pool is None or i in pool]
        if not ids or max(dense[i] for i in ids) < MIN_SCORE:
            return []
        kw = self.bm25(query)
        by_dense = sorted(ids, key=lambda i: -dense[i])
        by_kw = [i for i in sorted(ids, key=lambda i: -kw[i]) if kw[i] > 0]
        rrf = Counter()
        for weight, ranking in ((1.0, by_dense), (0.5, by_kw)):
            for r, i in enumerate(ranking[:60]):
                rrf[i] += weight / (20 + r)
        out, per_page = [], Counter()
        for i, _ in rrf.most_common():
            c = self.chunks[i]
            if per_page[c['url']] < 2:
                per_page[c['url']] += 1
                out.append({**c, 'score': dense[i]})
            if len(out) == k:
                break
        return out
    @torch.no_grad()
    def _draft(self, hits, task):
        sources = '\n'.join(f"[{i}] {h['title']}: {h['text']}" for i, h in enumerate(hits, 1))
        ids = self.tok.apply_chat_template(
            [{'role': 'system', 'content': SYSTEM},
             {'role': 'user', 'content': f'SOURCES:\n{sources}\n\n{task}'}],
            add_generation_prompt=True, return_tensors='pt', return_dict=True).to(self.device)
        out = self.llm.generate(**ids, max_new_tokens=180, do_sample=False,
                                temperature=None, top_p=None, top_k=None)
        return self.tok.decode(out[0, ids['input_ids'].shape[1]:], skip_special_tokens=True).strip()

    def verify(self, draft, hits):
        """Keep drafted sentences that one source sentence (or two neighbours) entails."""
        premises = []
        for n, h in enumerate(hits, 1):
            ss = split_sentences(h['text'])
            premises += [(n, s) for s in ss] + [(n, f'{a} {b}') for a, b in zip(ss, ss[1:])]
        kept, dropped = [], []
        for s in split_sentences(draft):
            claim = re.sub(r'\s*\[\d+\]', '', s)
            claim = re.sub(r'^(yes|no),\s+', '', claim, flags=re.I)
            if len(claim.split()) < 4 or claim.endswith('?'):
                dropped.append((s, 0.0))
                continue
            exact = next((n for n, p in premises if claim.lower() in p.lower()), None)
            if exact:
                kept.append((claim, exact, 1.0))
                continue
            p = self.nli.predict([(prem, claim) for _, prem in premises], apply_softmax=True,
                                 show_progress_bar=False)[:, ENTAIL]
            best = int(p.argmax())
            (kept.append((claim, premises[best][0], float(p[best]))) if p[best] >= MIN_ENTAIL
             else dropped.append((s, float(p[best]))))
        return kept, dropped

    def _supported_text(self, hits, task):
        draft = self._draft(hits, task)
        kept, dropped = self.verify(draft, hits)
        if kept:
            text = ' '.join(f'{c[0].upper()}{c[1:]} [{n}]' for c, n, _ in kept)
        else:
            first = ' '.join(split_sentences(hits[0]['text'])[:3])
            text = f'The closest guidance I found says: "{first}" [1]'
        return text, {'draft': draft, 'kept': kept, 'dropped': dropped, 'quoted_fallback': not kept}

    @staticmethod
    def _sources(chunks):
        return [{'n': i, 'org': c['org'], 'title': c['title'], 'url': c['url']}
                for i, c in enumerate(chunks, 1)]

    def ask(self, question):
        """Answer a general safety question from the knowledge base."""
        hits = self.retrieve(question)
        if not hits:
            return {'answer': NO_GUIDANCE, 'sources': [], 'hits': [], 'refused': True,
                    'debug': {}, 'disclaimer': DISCLAIMER}
        text, debug = self._supported_text(
            hits, f'Question: {question}\nAnswer in 2 to 4 sentences: what this situation is, '
                  'then what the person should do.')
        if not debug['quoted_fallback']:
            quote = ' '.join(split_sentences(hits[0]['text'])[:3])
            text += f'\n\nFrom the source: "{quote}" [1]'
        return {'answer': text, 'sources': self._sources(hits), 'hits': hits, 'refused': False,
                'debug': debug, 'disclaimer': DISCLAIMER}

    def explain(self, message, label, top_words=None):
        """Explain a classified message. top_words: e.g. the strongest SHAP words."""
        if label not in VERDICT:
            raise ValueError(f'unknown label {label!r}, expected one of {list(VERDICT)}')
        signs = [] if label == 'ham' else [
            s for s, (pat, _) in SIGNS.items() if re.search(pat, message, re.I)]
        parts, chunks, debug = [VERDICT[label]], [], {}
        if signs:
            parts.append('Warning signs found: ' + '; '.join(signs) + '.')
        if top_words:
            parts.append('Words that influenced the classifier: ' + ', '.join(top_words) + '.')
        if label != 'ham':
            hits = self.retrieve('. '.join([LABEL_QUERY[label]] + [SIGNS[s][1] for s in signs[:2]]),
                                 k=1, pool=self.why_pool[label])
            if hits:
                quote = ' '.join(split_sentences(hits[0]['text'])[:3])
                parts.append(f'Why it can be risky (from the source): "{quote}" [1]')
                chunks = list(hits)
        acts = []
        for a in self.actions[label]:
            n = next((i for i, c in enumerate(chunks, 1) if c['id'] == a['chunk']['id']), None)
            if n is None:
                chunks.append(a['chunk'])
                n = len(chunks)
            acts.append(f"- {a['text']} [{n}]")
        parts.append('What to do:\n' + '\n'.join(acts))
        return {'answer': '\n\n'.join(parts), 'sources': self._sources(chunks), 'hits': chunks,
                'signs': signs, 'refused': False, 'debug': debug, 'disclaimer': DISCLAIMER}


def show(out):
    print(out['answer'], '\n\nSources:')
    for s in out['sources']:
        print(f"  [{s['n']}] {s['org']}: {s['title']} ({s['url']})")
    print(f"\n{out['disclaimer']}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--message')
    ap.add_argument('--label', choices=list(VERDICT))
    ap.add_argument('--ask')
    a = ap.parse_args()
    if not a.ask and not (a.message and a.label):
        ap.error('use --ask, or --message together with --label')
    bot = SafetyAssistant()
    show(bot.ask(a.ask) if a.ask else bot.explain(a.message, a.label))
