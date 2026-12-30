# AI
Repository for AI Projects

## Lending policy assistant

Set `GROQ_API_KEY` in your environment or in a `.env` file, then start the Streamlit app:

```bash
uv sync
uv run streamlit run app.py
```

The app answers questions using the policy documents in `data/Text` and shows the retrieved
document chunks and response time with each answer.
