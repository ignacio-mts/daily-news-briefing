# Next Version Roadmap: Advanced News Harvesting

This document outlines the planned features and architectural roadmap for the next generation of the News Briefing tool.

## Key Goals
Expand harvesting capabilities beyond simple RSS feeds to support any website or social media platform, including those requiring authentication, driven by AI agentic navigation.

---

## 🚀 Proposed Features

### 1. LLM-Powered Web Navigation & Extraction
- **Scope**: Support for retrieving news from websites that do not offer RSS feeds.
- **Approach**:
  - Integrate a headless browser (e.g., Playwright or Selenium).
  - Use an LLM (either via API like OpenAI/Anthropic, or Local models) to navigate the DOM.
  - If information cannot be obtained from the DOM, use vision capabilities (screenshots) and text extraction to autonomously locate and retrieve articles or news items from a target URL.
- **Questions to Refine**:
  - Should we standardise on an existing browser agent framework (e.g., Browser-Use, Autogen), or build a custom lightweight solution?
  - Do we prefer local LLMs to save on API costs and improve privacy, or API-based LLMs for reliability and speed?

### 2. Authenticated Session Management
- **Scope**: Ability to traverse and harvest content from websites that require a user login (e.g., paid newsletters, premium news sites).
- **Approach**:
  - When authentication is needed, open a browser window to let the user manually authenticate.
  - Save the application state or token credentials securely so the system can reuse them in future runs until the session expires or is voided.
- **Questions to Refine**:
  - Where is the best place to store the session tokens/cookies locally so they remain secure but easily accessible to the agent?
  - How do we handle session expiration (e.g., gracefully detect a logged-out state and prompt the user to log in again)?

### 3. Social Network Integration
- **Scope**: Use social networks (e.g., Twitter/X, LinkedIn, Reddit, Substack) as primary news sources.
- **Approach**:
  - Define custom navigation/scraping steps or let the LLM handle dynamic social media interfaces.
  - Collect specific profiles, hashtags, or curated lists as defined in the configuration format.
- **Questions to Refine**:
  - Which social networks should we prioritize for the MVP of this feature?
  - Will we rely entirely on LLM UI navigation, or use unofficial/official APIs where available to ensure stability?

### ~~4. Visibility During Clustering~~ ✅ Done
- **Scope**: Clustering offers no visibility while it is running.
- **Approach**:
  - ~~Give visibility of what's going on during the clustering process (e.g., progress indicators, streaming logs, or intermediate updates).~~
  - **Implemented**: Each batch now prints a header, an LLM spinner, a preview of discovered cluster topics, a running total, and an animated cooldown progress bar between batches.

### 5. Modular Script Separation
- **Scope**: Separate the stages into different scripts (harvest, cluster, select, redact).
- **Approach**:
  - Enable calling each stage script one by one.
  - Provide a unified script (e.g., `getnews`) that can call them sequentially.

### 6. Parallelised Story Redaction
- **Scope**: Speed up the generation of the final briefing pieces by writing stories in parallel.
- **Approach**:
  - Run the `redact` phase asynchronously so multiple LLM calls can process `BriefingItem` instances simultaneously.
  - Gather and order the results based on the initial input sequence.
- **Questions to Refine**:
  - What is the optimal concurrency limit to avoid rate limiting on the LLM API provider?
  - Do we need a dedicated error-handling mechanism for partial failures during generation?

---

## 🛠️ Next Steps for Refinement
1. **Source Configuration Updates**: We need to decide how to represent these new dynamic sources in the `config.yaml` file alongside the existing RSS sources.
2. **Tooling Decisions**: Select the browser automation library and the LLM interfacing strategy.
3. **Drafting Architecture**: Map out how to separate the existing fast RSS pipeline from the slower, more resource-intensive LLM scraping pipeline.
