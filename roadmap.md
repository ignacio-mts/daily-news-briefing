# Next Version Roadmap: Advanced News Harvesting

This document outlines the planned features and architectural roadmap for the next generation of the News Briefing tool.

## Key Goals
Expand harvesting capabilities beyond simple RSS feeds to support any website or social media platform, including those requiring authentication, driven by AI agentic navigation.

---

## 🚀 Proposed Features

### Authenticated Session Management
- **Scope**: Ability to traverse and harvest content from websites that require a user login (e.g., paid newsletters, premium news sites).
- **Approach**:
  - When authentication is needed, open a browser window to let the user manually authenticate.
  - Save the application state or token credentials securely so the system can reuse them in future runs until the session expires or is voided.
- **Questions to Refine**:
  - Where is the best place to store the session tokens/cookies locally so they remain secure but easily accessible to the agent?
  - How do we handle session expiration (e.g., gracefully detect a logged-out state and prompt the user to log in again)?

### Social Network Integration
- **Scope**: Use social networks (e.g., Twitter/X, LinkedIn, Reddit, Substack) as primary news sources.
- **Approach**:
  - Define custom navigation/scraping steps or let the LLM handle dynamic social media interfaces.
  - Collect specific profiles, hashtags, or curated lists as defined in the configuration format.
- **Questions to Refine**:
  - Which social networks should we prioritize for the MVP of this feature?
  - Will we rely entirely on LLM UI navigation, or use unofficial/official APIs where available to ensure stability?


### Parallelised Story Redaction
- **Scope**: Speed up the generation of the final briefing pieces by writing stories in parallel.
- **Approach**:
  - Run the `redact` phase asynchronously so multiple LLM calls can process `BriefingItem` instances simultaneously.
  - Gather and order the results based on the initial input sequence.
- **Questions to Refine**:
  - What is the optimal concurrency limit to avoid rate limiting on the LLM API provider?
  - Do we need a dedicated error-handling mechanism for partial failures during generation?

### Automated Cron Scheduling
- **Scope**: Set up the system to run automatically every morning without manual intervention.
- **Approach**:
  - Create a cron job or systemd timer to execute the pipeline daily before the user wakes up.
  - Ensure the Python environment (`uv run`) and context are properly initialized in headless environments.

### Email Delivery System
- **Scope**: Send the final Markdown/HTML summary directly to the user's inbox.
- **Approach**:
  - Integrate an SMTP client script that takes the final output from the `publish` stage.
  - Configure sender credentials securely via environment variables (`.env`).

### Local TTS Audio Briefing (make_audio stage)
- **Scope**: Generate a readable, podcast-style audio version of the briefing using a local Text-To-Speech LLM, with support for specific regional accents (e.g. Rioplatense Spanish).
- **Approach**:
  - Implement a new `make_audio` stage at the end of the pipeline.
  - Use the **Kokoro** TTS model (82M parameters), specifically utilizing the Spanish-Argentinian (Español Argentino) voice model to achieve a Rioplatense accent.
  - Process the final summary text (from the redaction/editor phase) and output a `.wav` or `.mp3` file.
  - Potentially map different voices or pitch/speed shifts to different news categories.
  - Attach the audio file to the Email Delivery or save it to a cloud drive.

### VPS or Virtual Machine Hosting Deployment
- **Scope**: Host the News Briefing project on a VPS or cloud virtual machine like Railway for continuous operation.
- **Approach**:
  - Containerize the application or set up the deployment environment using `uv`.
  - Ensure the pipeline can run reliably in a headless cloud environment.
  - Set up environment variables securely on the host provider.
---

## 🛠️ Next Steps for Refinement
1. **Source Configuration Updates**: We need to decide how to represent these new dynamic sources in the `config.yaml` file alongside the existing RSS sources.
2. **Tooling Decisions**: Select the browser automation library and the LLM interfacing strategy.
3. **Drafting Architecture**: Map out how to separate the existing fast RSS pipeline from the slower, more resource-intensive LLM scraping pipeline.
