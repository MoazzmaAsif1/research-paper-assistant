import json
import os
import time
import urllib.parse
import urllib.request
from urllib.error import HTTPError

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from google import genai
except ImportError:
    genai = None

app = FastAPI(title="Research Paper Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ResearchPaper(BaseModel):
    title: str
    author: str
    abstract: str = ""
    introduction: str = ""
    literature_review: str = ""
    methodology: str = ""
    results: str = ""
    conclusion: str = ""
    references: str = ""


class SectionAssistRequest(BaseModel):
    paper_title: str = ""
    section_name: str
    draft_text: str = ""
    instruction: str = "Write clear, formal academic prose for this section."


def _fallback_academic_draft(req: SectionAssistRequest) -> str:
    title = req.paper_title.strip() or "Digital Media and Contemporary Culture"
    section = req.section_name.strip()
    draft = req.draft_text.strip()

    if draft:
        clean_draft = draft.rstrip(".")
        return (
            f"In the context of \"{title}\", {clean_draft}. Examining this aspect within the "
            f"{section.lower()} helps clarify how digital platforms, user behavior, and evolving "
            f"online trends shape contemporary discourse. Further analysis should support these "
            f"observations with verifiable empirical evidence and peer-reviewed literature."
        )

    templates = {
        "Abstract": (
            f"This paper investigates \"{title}\" by examining its core dynamics, underlying patterns, "
            f"and broader implications. Using a structured analytical approach, this study outlines key "
            f"concepts, reviews relevant literature, and highlights practical takeaways for researchers and "
            f"practitioners."
        ),
        "Introduction": (
            f"Rapid shifts in digital communication and online culture have brought renewed attention to "
            f"\"{title}\". Understanding how these trends emerge and spread is essential for evaluating their "
            f"influence on audiences, digital ecosystems, and everyday habits. This section introduces the "
            f"problem scope and states the primary objectives of the study."
        ),
        "Literature Review": (
            f"Prior scholarship related to \"{title}\" explores how recommendation systems, short-form "
            f"media, and participatory online communities shape attention and cultural trends. Existing studies "
            f"provide helpful background on digital engagement, while also pointing to the need for ongoing "
            f"examination as platform mechanics and user norms evolve."
        ),
        "Methodology": (
            f"To examine \"{title}\" systematically, this study follows a structured qualitative and "
            f"analytical review workflow. Relevant academic sources and topic observations are gathered, "
            f"categorized by theme, and synthesized to identify recurring patterns and limitations."
        ),
        "Results": (
            f"The findings regarding \"{title}\" indicate clear connections between platform visibility, "
            f"audience participation, and the rapid circulation of thematic trends. Rather than occurring in "
            f"isolation, these patterns reflect ongoing interactions between content creators, algorithms, and "
            f"viewers."
        ),
        "Conclusion": (
            f"This study concludes that \"{title}\" offers a meaningful lens for understanding modern digital "
            f"trends and audience behavior. Future research can build on these insights by incorporating larger "
            f"empirical datasets, comparative platform analysis, and longitudinal observations."
        ),
    }

    return templates.get(
        section,
        (
            f"This {section.lower()} addresses \"{title}\" using formal academic structure, clear "
            f"reasoning, and alignment with the central research question."
        ),
    )


@app.get("/")
def home():
    return {"message": "Research Paper Assistant is running"}


@app.post("/paper")
def create_paper(paper: ResearchPaper):
    sections = {
        "Abstract": paper.abstract.strip(),
        "Introduction": paper.introduction.strip(),
        "Literature Review": paper.literature_review.strip(),
        "Methodology": paper.methodology.strip(),
        "Results": paper.results.strip(),
        "Conclusion": paper.conclusion.strip(),
        "References": paper.references.strip(),
    }
    empty_sections = [name for name, text in sections.items() if not text]

    return {
        "status": "formatted",
        "title": paper.title.strip(),
        "author": paper.author.strip(),
        "sections": sections,
        "empty_sections": empty_sections,
    }


@app.get("/search-scholar")
def search_scholar(query: str, limit: int = 5):
    encoded_q = urllib.parse.quote(query)
    api_key = os.getenv("OPENALEX_API_KEY", "").strip()
    key_param = f"&api_key={urllib.parse.quote(api_key)}" if api_key else ""
    url = f"https://api.openalex.org/works?search={encoded_q}&per-page={limit}{key_param}"

    headers = {
        "User-Agent": "ResearchPaperAssistant/1.0 (mailto:student@example.com)",
    }

    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = json.loads(resp.read().decode("utf-8"))

            papers = []
            for item in raw.get("results", [])[:limit]:
                authors = ", ".join(
                    a.get("author", {}).get("display_name", "")
                    for a in item.get("authorships", [])[:3]
                    if a.get("author", {}).get("display_name")
                )
                year = item.get("publication_year", "")
                venue = (item.get("primary_location") or {}).get("source", {}) or {}
                venue_name = venue.get("display_name", "")
                summary_parts = [p for p in [authors, str(year) if year else "", venue_name] if p]

                link = (
                    item.get("doi")
                    or (item.get("primary_location") or {}).get("landing_page_url")
                    or item.get("id", "")
                )

                papers.append(
                    {
                        "title": item.get("title") or "Untitled Paper",
                        "link": link,
                        "snippet": f"Citations: {item.get('cited_by_count', 0)}",
                        "publication_summary": " • ".join(summary_parts),
                        "citations": item.get("cited_by_count", 0),
                    }
                )

            return {"query": query, "count": len(papers), "results": papers}
        except HTTPError as e:
            if e.code == 429 and attempt < 2:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                wait_sec = float(retry_after) if retry_after and retry_after.isdigit() else (attempt + 1) * 1.5
                time.sleep(min(wait_sec, 5.0))
                continue
            if e.code == 429:
                raise HTTPException(
                    status_code=429,
                    detail="OpenAlex rate limit reached (429). Please wait 15–30 seconds and try again.",
                )
            raise HTTPException(status_code=500, detail=f"Academic search failed: {str(e)}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Academic search failed: {str(e)}")


@app.post("/assist-section")
def assist_section(req: SectionAssistRequest):
    gemini_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    if gemini_key and genai is not None:
        prompt = (
            f"You are an academic research paper assistant.\n"
            f"Paper Title: {req.paper_title or 'Untitled Research'}\n"
            f"Section: {req.section_name}\n"
            f"Task: {req.instruction}\n\n"
            f"User Draft / Notes:\n{req.draft_text or '(No draft provided; write clear academic prose)'}\n\n"
            f"Write polished academic prose without inventing fake citations."
        )
        try:
            client = genai.Client(api_key=gemini_key)
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            if response and response.text:
                return {
                    "section_name": req.section_name,
                    "source": "gemini",
                    "ai_output": response.text,
                }
        except Exception:
            pass

    return {
        "section_name": req.section_name,
        "source": "fallback",
        "ai_output": _fallback_academic_draft(req),
    }