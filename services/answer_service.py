"""AI answer generation service for PolicyFinder.

After the search service retrieves the most relevant policies, this
module asks Gemini to write a concise answer **using only** the retrieved
policy text. It is deliberately strict:

* The answer is grounded entirely in the retrieved excerpts.
* Source policy IDs and titles are cited.
* If the retrieved information is not enough to answer, the model is
  instructed to say so explicitly instead of guessing.
* General knowledge is not allowed - the model may only rely on the
  evidence supplied.

The original retrieved excerpts are kept visible in the app separately
from the generated explanation, so users can always check the evidence
behind the answer.

Like the embedding service, the Gemini client is injectable so that the
generation logic can be unit tested offline.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


class AnswerError(Exception):
    """Raised when answer generation fails."""


SYSTEM_PROMPT = (
    "You are PolicyFinder, a helpful assistant that answers questions about "
    "a company's internal policies. "
    "You must answer ONLY using the policy excerpts provided in the "
    "EVIDENCE section. "
    "Rules you must follow:\n"
    "1. Do not use any outside knowledge or make up rules. If the evidence "
    "does not cover the question, say that the available policies do not "
    "cover it and do not guess.\n"
    "2. Keep answers concise, clear, and friendly. Reference the policy "
    "IDs that support your answer, for example (REF-001).\n"
    "3. If the evidence is insufficient or conflicting, state that clearly.\n"
    "4. Do not mention that the policies are fictional unless explicitly "
    "asked; just answer based on the provided text."
)


def _format_evidence(results: List[Dict[str, Any]]) -> str:
    """Build the evidence block shown to the model."""
    lines: List[str] = []
    for r in results:
        lines.append(
            f"[{r.get('policy_id', '?')}] "
            f"{r.get('title', '')} (category: {r.get('category', '')})\n"
            f"{r.get('content', '')}"
        )
    return "\n\n".join(lines)


class AnswerService:
    """Generates grounded answers from retrieved policies.

    Parameters
    ----------
    api_key:
        Gemini API key. Never logged.
    model:
        Generation model name, e.g. "gemini-1.5-flash".
    client:
        Optional pre-built Gemini generative model. If omitted, one is
        built from ``api_key``.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-1.5-flash",
        client: Optional[Any] = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self._client = client

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            import google.generativeai as genai
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise AnswerError(
                "The 'google-generativeai' package is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc
        if not self.api_key or not self.api_key.strip():
            raise AnswerError(
                "No Gemini API key provided. Add GEMINI_API_KEY to your "
                "environment or configure it in the sidebar."
            )
        genai.configure(api_key=self.api_key.strip())
        self._client = genai.GenerativeModel(self.model)
        return self._client

    def generate_answer(
        self,
        question: str,
        results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Return a dict with the answer and its sources.

        Returns:
            {
                "answer": str,
                "sources": [{"policy_id", "title", "category"}, ...],
                "used_evidence": bool,
            }

        If generation fails, ``answer`` holds an error message and
        ``error`` is populated.
        """
        if not results:
            return {
                "answer": (
                    "I could not find any policies that relate to your "
                    "question. Please try rephrasing it, or check that the "
                    "policy index has been built."
                ),
                "sources": [],
                "used_evidence": False,
            }

        evidence = _format_evidence(results)
        prompt = (
            f"QUESTION:\n{question}\n\n"
            f"EVIDENCE (retrieved policy excerpts - use only this):\n"
            f"{evidence}\n\n"
            "ANSWER:"
        )

        try:
            client = self._get_client()
            response = client.generate_content(prompt)
            text = self._extract_text(response)
        except AnswerError:
            raise
        except Exception as exc:
            return {
                "answer": (
                    "I was unable to generate an answer right now. "
                    f"({exc})"
                ),
                "sources": [],
                "used_evidence": bool(results),
                "error": str(exc),
            }

        sources = [
            {
                "policy_id": r.get("policy_id", ""),
                "title": r.get("title", ""),
                "category": r.get("category", ""),
            }
            for r in results
        ]
        return {
            "answer": text,
            "sources": sources,
            "used_evidence": True,
        }

    @staticmethod
    def _extract_text(response) -> str:
        """Extract the answer text from a Gemini response."""
        if response is None:
            raise AnswerError("Gemini returned an empty response.")
        # google-generativeai: response.text
        if hasattr(response, "text") and response.text:
            return str(response.text)
        # Fallback: response.candidates[0].content.parts[0].text
        candidates = getattr(response, "candidates", None)
        if candidates:
            candidate = candidates[0]
            content = getattr(candidate, "content", None)
            if content is not None:
                parts = getattr(content, "parts", None)
                if parts:
                    text = "".join(getattr(p, "text", "") for p in parts)
                    if text:
                        return text
        # Dict-style response
        if isinstance(response, dict):
            if response.get("text"):
                return str(response["text"])
            for candidate in response.get("candidates", []) or []:
                content = candidate.get("content", {})
                parts = content.get("parts", []) if isinstance(content, dict) else []
                text = "".join(p.get("text", "") for p in parts)
                if text:
                    return text
        raise AnswerError("Could not read the text from the Gemini response.")
