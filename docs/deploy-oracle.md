# Deploying EvidenceFlow AI on Oracle Cloud (ARM64, 2 OCPU, 12 GB RAM)

This guide walks through deploying the full EvidenceFlow stack on an **Oracle Cloud Always Free Ampere ARM64 VM** (`VM.Standard.A1.Flex`, 2 OCPU, 12 GB RAM) with **Caddy automatic HTTPS** and **Streamlit** as the only public service.

> **Security model:** Only TCP ports **22** (SSH) and **443** (HTTPS via Caddy) are opened to the internet. Caddy proxies **only** to `streamlit:8501`. FastAPI (`:8000`), `/metrics`, PostgreSQL, Qdrant, Neo4j, and Redis bind strictly to `127.0.0.1` or the internal Docker network (`evidenceflow-net`) and are never reachable from the internet.

---

## 1. Create the Oracle Cloud VM

1. Sign in to Oracle Cloud Console and open **Compute -> Instances -> Create Instance**.
2. **Image:** Ubuntu 24.04 Minimal (or 22.04) **aarch64**.
3. **Shape:** **Ampere** -> `VM.Standard.A1.Flex` -> **2 OCPUs**, **12 GB memory**.
4. **Boot volume:** Default 46+ GB (50–100 GB recommended for Docker images, HuggingFace/FastEmbed ONNX models, and daily backups).
5. **Networking:** Assign a public IPv4 address and upload your SSH public key.

---

## 2. Open Only Ports 22 and 443

### A. Oracle VCN Security List
1. Go to your instance's **Virtual Cloud Network -> Subnet -> Security List -> Ingress Rules**.
2. Keep **only** these two public TCP ingress rules:
   - Source `0.0.0.0/0` (or your IP for SSH), Destination Port `22` (TCP) — SSH
   - Source `0.0.0.0/0`, Destination Port `443` (TCP + UDP optional for HTTP/3) — HTTPS (Caddy)
3. Do **not** open ports `80`, `5432`, `6333`, `6379`, `6380`, `7474`, `7687`, `8000`, or `8501`.
   *(Caddy uses the ACME **TLS-ALPN-01** challenge over port `443`, so port `80` does not need to be opened.)*

### B. Ubuntu Host Firewall (OCI Ubuntu images block 443 by default)
SSH into the VM and allow only `22` and `443`:
```bash
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p udp --dport 443 -j ACCEPT
sudo netfilter-persistent save
```

---

## 3. Install Docker & Docker Compose

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
newgrp docker
docker --version
docker compose version
```

---

## 4. Clone the Repository

```bash
git clone https://github.com/Pranav2119/EvidenceFlow.git
cd EvidenceFlow
```

---

## 5. Create `.env`

Copy the template and replace every placeholder password and key:

```bash
cp .env.example .env
chmod 600 .env
nano .env
```

Required production values in `.env`:
```env
APP_ENV=production
DEMO_MODE=true
CADDY_SITE_ADDRESS=your-domain.example.com

# Strong unique secrets (production refuses *_secret dev placeholders)
POSTGRES_PASSWORD=<generate-strong-password>
POSTGRES_APP_PASSWORD=<generate-strong-password>
QDRANT_API_KEY=<generate-strong-key>
NEO4J_PASSWORD=<generate-strong-password-min-8-chars>
REDIS_PASSWORD=<generate-strong-password>
REDIS_SECURITY_PASSWORD=<generate-strong-password>

# Server-only API key (Streamlit reads this server-side; never sent to browser)
API_KEY=<generate-strong-random-api-key>

# Optional live Gemini synthesis (leave blank for deterministic offline fallback)
GEMINI_API_KEY=<your-google-ai-studio-key>
GEMINI_MODEL=gemini-3.5-flash-lite

# Optional tuning for 2 OCPU ARM latency (default pool=6; set 3 to reduce P95 tail)
RERANKER_CANDIDATE_POOL=6
FASTEMBED_THREADS=2
```

> **No custom domain yet?** Leave `CADDY_SITE_ADDRESS=localhost` or set `CADDY_SITE_ADDRESS=:443` with `tls internal` in `Caddyfile` for testing, or use a free DuckDNS subdomain pointed at the VM's public IP for automatic Let's Encrypt HTTPS.

---

## 6. Start the Stack

```bash
docker compose up -d --wait
```

On first boot, `evidenceflow-app` runs PostgreSQL migrations, initializes the Neo4j schema, and loads the pre-computed Qdrant hybrid vectors (`data/processed/chunks_fastembed_vectors.npz`). Verify everything is healthy:

```bash
docker compose ps
curl -s http://127.0.0.1:8000/health
```

Open `https://<your-domain>` in a browser to access the public Streamlit demo UI.

---

## 7. Memory Budget (< 8 GB) & Backups

| Service | Container Limit | Notes |
| :--- | :---: | :--- |
| `app` (FastAPI + ONNX) | `2560m` | `cpus: 2.0`, FastEmbed BGE + BM25 + MiniLM |
| `neo4j` | `1536m` | Explicit `512m` initial/max heap + `256m` pagecache |
| `qdrant` | `1024m` | Native dense + sparse vector store |
| `postgres` | `768m` | Checkpoints, `turns`, `step_ledger`, `claim_audit` |
| `streamlit` | `512m` | Public demo UI (`DEMO_MODE=true`), internal network only |
| `redis` | `384m` | 5-layer scoped cache (`--maxmemory 256mb`) |
| `redis-security` | `192m` | Rate limits, budgets, thread ownership (`--maxmemory 128mb`) |
| `caddy` | `128m` | Automatic HTTPS reverse proxy (`443` -> `streamlit:8501`) |
| `backup` | `128m` | Daily `pg_dump` + `neo4j_data` archive (7-day retention) |
| **Total Ceiling** | **7232m (~7.06 GiB)** | Leaves ~4.9 GiB headroom on a 12 GB VM |

Trigger a manual backup anytime:
```bash
docker compose run --rm backup --once
```
Backups are stored in the `evidenceflow_backup_data` Docker volume (`/backups/postgres` and `/backups/neo4j`).
