# Deployment

The public [Streamlit app](https://rag.safronspace.ru/) runs behind Caddy. The [GitHub Actions workflow](../.github/workflows/deploy.yml) builds and deploys the Docker image on pushes to `main` or when triggered manually.

The server needs Docker Compose, a prepared Qdrant index under `/mnt/storage/factorio-rag/data/qdrant_db`, a writable cache directory at `/mnt/storage/factorio-rag/cache`, and a private `/mnt/storage/factorio-rag/.env` based on [app.env.example](app.env.example). The deployment workflow expects the `RAG_DEPLOY_SSH_KEY` repository secret.

Use `EMBEDDING_MODEL=intfloat/multilingual-e5-large` and `VECTOR_SIZE=1024` in the server `.env`. An older 384-dimensional database needs to be rebuilt with E5 before use. After changing the `.env`, apply it with `docker compose -f deploy/compose.yaml up -d` from `/mnt/storage/factorio-rag`.

Check [Streamlit health](https://rag.safronspace.ru/_stcore/health) and send a question in the public chat to verify retrieval and answer generation.
