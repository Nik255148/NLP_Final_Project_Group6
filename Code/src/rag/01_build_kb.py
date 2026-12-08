"""FinBuddy RAG step 1: build the safety knowledge base.

Downloads a fixed list of US government consumer-safety pages, extracts the main text,
splits it into chunks, embeds them (bge-small-en-v1.5) and stores a FAISS index.
Pages are cached in data/raw_pages/, so re-runs do not download again.

Output: data/kb_chunks.json, data/kb.faiss, data/kb_sources.csv
Run:    python 01_build_kb.py
"""
from pathlib import Path
import csv
import datetime
import hashlib
import json
import re
import time
import urllib.request

import faiss
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

DATA = Path(__file__).resolve().parent / 'data'
RAW = DATA / 'raw_pages'
EMBEDDER = 'BAAI/bge-small-en-v1.5'     # sentence-transformers model
MAX_WORDS = 130          # keeps each chunk on one topic
MIN_PAGE_WORDS = 80      # shorter pages are menus or error pages

C = 'https://www.consumerfinance.gov/'
SOURCES = {
    'CISA': ['https://www.cisa.gov/secure-our-world/recognize-and-report-phishing',
             'https://www.cisa.gov/secure-our-world/use-strong-passwords',
             'https://www.cisa.gov/secure-our-world/turn-mfa'],
    'CFPB': [C + 'ask-cfpb/' + s for s in [
        'what-are-some-common-types-of-fraud-and-scams-en-2092/',
        'what-are-some-classic-warning-signs-of-possible-fraud-and-scams-en-2094/',
        'i-received-an-email-from-my-bank-or-credit-union-asking-me-to-verify-my-account-information-what-should-i-do-en-999/',
        'someone-bought-something-i-was-selling-online-and-sent-me-a-check-or-money-order-for-more-than-the-price-of-the-item-they-asked-me-to-send-back-the-difference-should-i-be-worried-en-997/',
        'what-is-a-money-mule-en-2108/', 'who-do-i-contact-for-help-with-a-scam-or-fraud-en-1777/',
        'how-can-i-recognize-mail-fraud-en-2049/', 'how-can-i-spot-identity-theft-en-1359/',
        'what-is-identity-theft-en-1243/', 'what-do-i-do-if-i-am-a-victim-of-identity-theft-en-31/',
        'how-do-i-tell-if-a-debt-collector-is-legitimate-or-a-scam-en-1699/',
        'how-can-i-tell-a-credit-repair-scam-from-a-reputable-credit-counselor-en-1343/',
        'how-do-i-get-my-money-back-after-i-discover-an-unauthorized-transaction-or-money-missing-from-my-bank-account-en-1017/',
        'am-i-responsible-for-unauthorized-charges-if-my-credit-cards-are-lost-or-stolen-en-29/',
        'what-are-mortgage-loan-modification-scams-en-272/',
        'how-do-i-avoid-scams-and-fraud-after-a-disaster-en-1529/']]
        + [C + 'about-us/protect-yourself-from-cfpb-imposter-scams/'],
    'USA.gov': ['https://www.usa.gov/' + s for s in [
        'identity-theft', 'imposter-scams', 'common-scams-frauds', 'unemployment-scams',
        'where-report-scams']],
    'IRS': ['https://www.irs.gov/help/' + s for s in [
        'tax-scams', 'tax-scams/if-you-were-scammed',
        'report-fraud/report-fake-irs-treasury-or-tax-related-emails-and-messages']]
        + ['https://www.irs.gov/newsroom/how-taxpayers-can-protect-themselves-from-gift-card-scams'],
    'IC3 (FBI)': ['https://www.ic3.gov/CrimeInfo/' + s for s in [
        'AccountTakeover', 'BEC', 'Cryptocurrency', 'ElderFraud', 'Investment',
        'TechSupportGovImpersonation']],
    'FDIC': ['https://www.fdic.gov/consumer-resource-center/' + s for s in [
        '2025-06/bank-impersonation-scams-and-fake-banks', '2025-07/scams-targeting-older-adults',
        '2025-10/protect-your-finances-and-identity-online']],
    'OCC': ['https://www.occ.gov/topics/consumers-and-communities/consumer-protection/'
            'fraud-resources/types-of-consumer-fraud.html'],
    'NCUA': ['https://mycreditunion.gov/protect-your-money/prevention/frauds-scams'],
    'Federal Reserve': ['https://www.federalreserve.gov/consumerscommunities/fraud-scams.htm'],
    'USPIS': ['https://www.uspis.gov/' + s for s in [
        'imposter-scams', 'tips-prevention/cybercrime', 'tips-prevention/financial-fraud',
        'tips-prevention/identity-theft', 'tips-prevention/mail-fraud']],
}


def fetch(url):
    path = RAW / (hashlib.sha1(url.encode()).hexdigest()[:16] + '.html')
    if not path.exists():
        req = urllib.request.Request(url, headers={'User-Agent': 'python-urllib'})
        with urllib.request.urlopen(req, timeout=30) as r:
            path.write_bytes(r.read())
        time.sleep(1)
    return path.read_bytes()


def extract(html):
    """Return (title, [(heading, [paragraphs]), ...]) from the main content of a page."""
    soup = BeautifulSoup(html, 'html.parser')
    title = re.split(r'\s+[|]\s+', soup.title.get_text(' ', strip=True) if soup.title else '')[0]
    if soup.h1:
        title = soup.h1.get_text(' ', strip=True) or title
    main = soup.find('main') or soup.find(id='main-content') or soup.body
    for tag in main(['script', 'style', 'nav', 'header', 'footer', 'form', 'aside', 'noscript',
                     'button', 'svg']):
        tag.decompose()
    sections, head, buf = [], '', []
    for el in main.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'li']):
        if el.name == 'li' and el.find(['p', 'li']):
            continue                       # its children are visited on their own
        t = re.sub(r'\s+', ' ', el.get_text(' ', strip=True))
        t = re.sub(r'\s+([.,;:!?])', r'\1', t)
        if el.name[0] == 'h':
            if buf:
                sections.append((head, buf))
            head, buf = t, []
        elif '(We Can Secure Our World)' in head or 'Audio Description' in t:
            continue                       # video transcripts, not guidance
        elif len(t.split()) >= 4 and t not in buf:
            buf.append(t)
    if buf:
        sections.append((head, buf))
    return title, sections


def chunk(sections):
    for head, paras in sections:
        cur, n = [], 0
        for p in paras:
            for piece in re.split(r'(?<=[.!?])\s+', p):
                w = len(piece.split())
                if cur and n + w > MAX_WORDS:
                    yield head, ' '.join(cur)
                    cur, n = [], 0
                cur.append(piece)
                n += w
        if n >= 12:
            yield head, ' '.join(cur)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    chunks, rows, seen = [], [], set()
    for org, urls in SOURCES.items():
        for url in urls:
            try:
                title, sections = extract(fetch(url))
            except Exception as e:
                print(f'SKIP {url}: {e}')
                continue
            words = sum(len(p.split()) for _, ps in sections for p in ps)
            if words < MIN_PAGE_WORDS:
                print(f'SKIP {url}: only {words} words')
                continue
            n0 = len(chunks)
            for head, text in chunk(sections):
                if text in seen:
                    continue
                seen.add(text)
                chunks.append({'id': len(chunks), 'org': org, 'title': title, 'heading': head,
                               'url': url, 'text': text})
            if len(chunks) > n0:           # 0 new chunks = duplicate of another page
                rows.append([org, title, url, words, len(chunks) - n0, datetime.date.today()])
    emb = SentenceTransformer(EMBEDDER).encode(
        [f"{' '.join(c['title'].split()[:8])}. {c['heading']}. {c['text']}" for c in chunks],
        normalize_embeddings=True, show_progress_bar=False)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(DATA / 'kb.faiss'))
    (DATA / 'kb_chunks.json').write_text(json.dumps(chunks, indent=1, ensure_ascii=False), 'utf-8')
    with open(DATA / 'kb_sources.csv', 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows([['org', 'title', 'url', 'words', 'chunks', 'fetched'], *rows])
    print(f'{len(rows)} pages -> {len(chunks)} chunks')


if __name__ == '__main__':
    main()
