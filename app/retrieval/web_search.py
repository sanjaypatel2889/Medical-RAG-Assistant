"""
Web Search Module
=================
Web search fallback for when RAG retrieval doesn't find relevant content.

This module provides:
- Web search using DuckDuckGo (no API key required)
- Medical-focused search queries
- Result filtering and formatting
- Source citation for web results
"""

import time
import re
from typing import Optional
from dataclasses import dataclass

from app.core.config import settings
from app.utils.logger import logger


@dataclass
class WebSearchResult:
    """
    A single web search result.

    Attributes:
        title: Page title
        snippet: Text snippet/description
        url: Source URL
        source: Domain name
    """
    title: str
    snippet: str
    url: str
    source: str

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "title": self.title,
            "snippet": self.snippet,
            "url": self.url,
            "source": self.source,
        }


@dataclass
class WebSearchContext:
    """
    Context retrieved from web search.

    Attributes:
        query: Original query
        context_text: Assembled context from web results
        results: List of search results
        search_time_ms: Time taken for search
        is_web_sourced: Always True for web results
    """
    query: str
    context_text: str
    results: list[WebSearchResult]
    search_time_ms: float
    is_web_sourced: bool = True

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "query": self.query,
            "context_text": self.context_text,
            "num_results": len(self.results),
            "results": [r.to_dict() for r in self.results],
            "search_time_ms": self.search_time_ms,
            "is_web_sourced": self.is_web_sourced,
        }


class MedicalWebSearcher:
    """
    Web search for medical information.

    Uses DuckDuckGo search to find relevant medical information
    when local documents don't contain the answer.
    """

    # Medical-focused search suffixes
    MEDICAL_SUFFIXES = [
        "medical information",
        "clinical guidelines",
        "healthcare",
    ]

    # Trusted medical domains to prioritize
    TRUSTED_DOMAINS = [
        "nih.gov",
        "cdc.gov",
        "who.int",
        "mayoclinic.org",
        "webmd.com",
        "medlineplus.gov",
        "healthline.com",
        "clevelandclinic.org",
        "hopkinsmedicine.org",
        "ncbi.nlm.nih.gov",
    ]

    def __init__(
        self,
        max_results: int = 5,
        timeout: int = 10,
    ):
        """
        Initialize the web searcher.

        Args:
            max_results: Maximum number of results to return
            timeout: Search timeout in seconds
        """
        self.max_results = max_results
        self.timeout = timeout
        self._ddgs = None

    def _get_ddgs(self):
        """Lazy load DuckDuckGo search."""
        if self._ddgs is None:
            try:
                from duckduckgo_search import DDGS
                self._ddgs = DDGS()
            except ImportError:
                logger.warning("duckduckgo-search not installed, using requests fallback")
                self._ddgs = None
        return self._ddgs

    def _enhance_query(self, query: str) -> str:
        """
        Enhance query with medical context.

        Args:
            query: Original query

        Returns:
            Enhanced query string
        """
        query_lower = query.lower()

        # Check if query already has medical context
        medical_terms = ["medical", "health", "treatment", "symptoms", "diagnosis", "clinical"]
        has_medical_context = any(term in query_lower for term in medical_terms)

        if not has_medical_context:
            return f"{query} medical information"
        return query

    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL."""
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            domain = parsed.netloc
            # Remove 'www.' prefix
            if domain.startswith("www."):
                domain = domain[4:]
            return domain
        except Exception:
            return "Unknown"

    def _search_with_ddgs(self, query: str) -> list[dict]:
        """
        Search using DuckDuckGo.

        Args:
            query: Search query

        Returns:
            List of search result dicts
        """
        ddgs = self._get_ddgs()
        if ddgs is None:
            return self._search_with_requests(query)

        try:
            results = list(ddgs.text(
                query,
                max_results=self.max_results * 2,  # Get more to filter
                region="wt-wt",  # Worldwide
                safesearch="moderate",
            ))
            return results
        except Exception as e:
            logger.warning(f"DuckDuckGo search failed: {e}")
            return self._search_with_requests(query)

    def _search_with_requests(self, query: str) -> list[dict]:
        """
        Fallback search using requests (HTML scraping).

        Args:
            query: Search query

        Returns:
            List of search result dicts
        """
        try:
            import requests
            from urllib.parse import quote_plus

            # Use DuckDuckGo HTML version
            url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }

            response = requests.get(url, headers=headers, timeout=self.timeout)
            response.raise_for_status()

            # Parse results using regex (simple extraction)
            results = []
            html = response.text

            # Find result blocks
            pattern = r'<a class="result__a" href="([^"]+)"[^>]*>([^<]+)</a>.*?<a class="result__snippet"[^>]*>([^<]+)</a>'
            matches = re.findall(pattern, html, re.DOTALL)

            for href, title, snippet in matches[:self.max_results * 2]:
                results.append({
                    "href": href,
                    "title": title.strip(),
                    "body": snippet.strip(),
                })

            return results

        except Exception as e:
            logger.error(f"Requests fallback search failed: {e}")
            return []

    def _prioritize_results(self, results: list[dict]) -> list[dict]:
        """
        Prioritize results from trusted medical sources.

        Args:
            results: Raw search results

        Returns:
            Sorted results with trusted sources first
        """
        def get_priority(result: dict) -> int:
            url = result.get("href", result.get("link", "")).lower()
            for i, domain in enumerate(self.TRUSTED_DOMAINS):
                if domain in url:
                    return i
            return len(self.TRUSTED_DOMAINS) + 1

        return sorted(results, key=get_priority)

    def search(self, query: str) -> WebSearchContext:
        """
        Search the web for medical information.

        Args:
            query: User query

        Returns:
            WebSearchContext with results
        """
        start_time = time.perf_counter()

        # Enhance query with medical context
        enhanced_query = self._enhance_query(query)
        logger.info(f"Web search: '{enhanced_query}'")

        # Perform search
        raw_results = self._search_with_ddgs(enhanced_query)

        # Prioritize trusted sources
        prioritized = self._prioritize_results(raw_results)

        # Convert to WebSearchResult objects
        results = []
        context_parts = []

        for i, raw in enumerate(prioritized[:self.max_results]):
            url = raw.get("href", raw.get("link", ""))
            title = raw.get("title", "Untitled")
            snippet = raw.get("body", raw.get("snippet", ""))

            # Clean up snippet
            snippet = re.sub(r'\s+', ' ', snippet).strip()

            if not snippet:
                continue

            source = self._extract_domain(url)

            result = WebSearchResult(
                title=title,
                snippet=snippet,
                url=url,
                source=source,
            )
            results.append(result)

            # Build context text
            context_parts.append(
                f"[Web Source {i + 1}: {source}]\n"
                f"Title: {title}\n"
                f"{snippet}"
            )

        context_text = "\n\n".join(context_parts)
        search_time_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            f"Web search complete | Query: '{query[:50]}' | "
            f"Results: {len(results)} | Time: {search_time_ms:.1f}ms"
        )

        return WebSearchContext(
            query=query,
            context_text=context_text,
            results=results,
            search_time_ms=search_time_ms,
            is_web_sourced=True,
        )


# =============================================================================
# Convenience functions
# =============================================================================
_default_searcher: Optional[MedicalWebSearcher] = None


def get_web_searcher() -> MedicalWebSearcher:
    """Get the default web searcher instance."""
    global _default_searcher
    if _default_searcher is None:
        _default_searcher = MedicalWebSearcher()
    return _default_searcher


def search_web(query: str) -> WebSearchContext:
    """
    Quick function to search the web.

    Args:
        query: User query

    Returns:
        WebSearchContext with results
    """
    searcher = get_web_searcher()
    return searcher.search(query)
