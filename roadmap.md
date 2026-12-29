# Roadmap: Advanced News Harvesting

This document outlines the planned and completed features for the News Briefing pipeline.

---

## 📡 Pending Sources

Fuentes a agregar al `config.yaml`. Algunas requieren scraping web (no tienen RSS); otras necesitan autenticación.

### Periodismo de investigación / leaks

| Nombre | URL | RSS disponible | Notas |
|--------|-----|---------------|-------|
| **FitraLeaks** | https://filtraleaks.com/ | por verificar | Leaks Argentina |
| **ICIJ** | https://www.icij.org/ | https://www.icij.org/feed/ | Pandora Papers, Panama Papers, etc. |
| **OCCRP** | https://www.occrp.org/ | https://www.occrp.org/en/feed/ | Crimen organizado y corrupción, 60 países |
| **Bellingcat** | https://www.bellingcat.com/ | https://www.bellingcat.com/feed/ | OSINT e investigación abierta |
| **ProPublica** | https://www.propublica.org/ | https://feeds.propublica.org/propublica/main | Investigación EE.UU., énfasis en abuso de poder |
| **DDoSecrets** | https://ddosecrets.com/ | web scraping | Sucesor de WikiLeaks, leaks de oligarcas y corrupción |
| **WikiLeaks** | https://wikileaks.org/ | web scraping | Documentos clasificados (acceso limitado) |

> **Nota**: The Intercept ya está en `world_news`. La Nación, Perfil e Infobae ya están en `argentina`.

---

## 🚀 Pending Features

### Email Newsletter Ingestion
- **Scope**: Read email newsletters from the user's inbox and use them as news sources.
- **Approach**:
  - Connect to a Gmail/IMAP mailbox (e.g., via the Gmail API or `imaplib`) and fetch unread newsletter emails from a configurable list of senders or labels.
  - **Initial newsletters to support**:
    - **The Batch** (DeepLearning.AI) — weekly AI news digest
    - **LatamList** — Latin American tech & startup news
  - Extract the HTML/text body of each email and feed it into the existing harvesting pipeline as a source.
  - Mark processed emails as read or archive them to avoid reprocessing.
- **Questions to Refine**:
  - Should we use the Gmail API (OAuth) or plain IMAP for broader compatibility?
  - How do we handle newsletters that are mostly images or heavily encoded HTML?
  - Should there be a dedicated Gmail label (e.g., `briefing/newsletter`) to scope which emails are ingested?

### Notion Daily Tasks
- **Scope**: Incluir un resumen de las tareas del día desde Notion como sección del briefing.
- **Approach**:
  - Conectarse a la Notion API usando un integration token para leer una base de datos de tareas configurable.
  - Filtrar las tareas con fecha de vencimiento igual al día actual o marcadas como "hoy".
  - Generar una sección "Tareas del día" en el briefing con título, estado y prioridad de cada tarea.
- **Questions to Refine**:
  - ¿Qué base de datos/página de Notion se usa como fuente? (configurable por `database_id` en `config.yaml`)
  - ¿Qué propiedades de la base de datos se mapean a fecha, estado y prioridad?
  - ¿Se incluyen solo tareas pendientes o también las completadas para dar contexto de progreso?

### Google Calendar Daily Agenda
- **Scope**: Incluir un resumen de los eventos del día y los próximos días como una sección del briefing.
- **Approach**:
  - Conectarse a la Google Calendar API (OAuth 2.0) para leer eventos del calendario del usuario.
  - Obtener eventos del día actual y un horizonte configurable (e.g., próximos 3 días).
  - Generar una sección de "Agenda" en el briefing con hora, título y descripción de cada evento.
  - Soportar múltiples calendarios (personal, trabajo, feriados) filtrables por configuración.
- **Questions to Refine**:
  - ¿Cómo almacenar el token OAuth de Google de forma segura junto con las demás credenciales del proyecto?
  - ¿Se deben incluir eventos de todo el día (all-day) de la misma forma que los con horario?
  - ¿El resumen de agenda va integrado en el audio del briefing o se menciona por separado al inicio?

### Social Network Integration
- **Scope**: Use social networks (e.g., Twitter/X, LinkedIn, Reddit, Substack) as primary news sources.
- **Approach**:
  - Define custom navigation/scraping steps or let the LLM handle dynamic social media interfaces.
  - Collect specific profiles, hashtags, or curated lists as defined in the configuration format.
- **Questions to Refine**:
  - Which social networks should we prioritize for the MVP of this feature?
  - Will we rely entirely on LLM UI navigation, or use unofficial/official APIs where available to ensure stability?

### Authenticated Session Management
- **Scope**: Ability to traverse and harvest content from websites that require a user login (e.g., paid newsletters, premium news sites).
- **Approach**:
  - When authentication is needed, open a browser window to let the user manually authenticate.
  - Save the application state or token credentials securely so the system can reuse them in future runs until the session expires or is voided.
- **Questions to Refine**:
  - Where is the best place to store the session tokens/cookies locally so they remain secure but easily accessible to the agent?
  - How do we handle session expiration (e.g., gracefully detect a logged-out state and prompt the user to log in again)?


---

## ✅ Completed Features

### Automated Cron Scheduling
- GitHub Actions cron `17 9 * * *` = 09:17 UTC = **06:17 ART**. Timeout: 90 min. Disparo manual con `workflow_dispatch`. El contenedor Docker usa otro horario (`RUN_AT_UTC`, default 09:30 UTC).

### Email Delivery System
- Gmail SMTP SSL (port 465). Sends PDF + MP3 (or WAV fallback) as attachments to the configured recipient.

### TTS Audio Briefing (`make_audio` stage)
- Gemini 2.5 Pro Preview TTS as primary provider; OpenAI `gpt-4o-mini-tts` (Rioplatense instructions) as fallback.
- Chunks → WAV → MP3 via ffmpeg. Delivers WAV if ffmpeg conversion fails.
- Preceded by a `write_script` stage (Gemini 2.5 Pro, radio-style script at temperature 0.7).

### Parallelised Story Redaction
- `redact` stage runs 15 concurrent LLM calls (`BriefingItem` per story). Results are ordered by original input sequence.

### Stateful News (Deduplicación entre ediciones)
- Stage `dedup` corre entre `cluster` y `select`. Compara clusters nuevos contra historial de 14 días usando similitud coseno (threshold 0.75) sobre embeddings `paraphrase-multilingual-MiniLM-L12-v2`.
- Al finalizar cada ejecución exitosa, guarda las noticias seleccionadas en `workspace/briefing_history.jsonl`. No-fatal si el historial no existe.
