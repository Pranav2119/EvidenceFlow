# Deploying EvidenceFlow AI on Oracle Cloud (ARM64, 2 OCPU, 12 GB RAM)

This guide walks through deploying the full EvidenceFlow stack on an **Oracle Cloud Always Free Ampere ARM64 VM** (`VM.Standard.A1.Flex`, 2 OCPU, 12 GB RAM) with **Caddy automatic HTTPS** and **Streamlit** as the only public service.

> **Security model:** Only TCP ports **22** (SSH), **80** (HTTP redirect to HTTPS / ACME challenge), and **443** (HTTPS via Caddy) are opened to the internet. Caddy proxies **only** to `streamlit:8501`. FastAPI (`:8000`), `/metrics`, PostgreSQL, Qdrant, Neo4j, and Redis bind strictly to `127.0.0.1` or the internal Docker network (`evidenceflow-net`) and are never reachable from the internet.

---

## 1. Create the Oracle Cloud VM

1. Sign in to Oracle Cloud Console and open **Compute -> Instances -> Create Instance**.
2. **Image:** Ubuntu 24.04 Minimal (or 22.04) **aarch64**.
3. **Shape:** **Ampere** -> `VM.Standard.A1.Flex` -> **2 OCPUs**, **12 GB memory**.
4. **Boot volume:** Default 46+ GB (50–100 GB recommended for Docker images, HuggingFace/FastEmbed ONNX models, and daily backups).
5. **Networking:** Assign a public IPv4 address and upload your SSH public key.

---

## 2. Open Ports 22, 80, and 443

### A. Oracle VCN Security List
1. Go to your instance's **Virtual Cloud Network -> Subnet -> Security List -> Ingress Rules**.
2. Keep **only** these public ingress rules:
   - Source `0.0.0.0/0` (or your IP), Destination Port `22` (TCP) — SSH
   - Source `0.0.0.0/0`, Destination Port `80` (TCP) — HTTP (redirects to HTTPS + Let's Encrypt HTTP-01)
   - Source `0.0.0.0/0`, Destination Port `443` (TCP and UDP optional for HTTP/3) — HTTPS (Caddy)
3. Do **not** open ports `5432`, `6333`, `6379`, `6380`, `7474`, `7687`, `8000`, or `8501`.

### B. Ubuntu Host `iptables` Rules (Required on OCI Ubuntu Images)
Oracle Cloud's Ubuntu images ship with a default `iptables` `REJECT` rule in the `INPUT` chain that blocks ports `80` and `443` even after you open them in the VCN Security List. Insert `ACCEPT` rules **before** that `REJECT` rule (`-I INPUT 6` or check rule numbers with `sudo iptables -L INPUT --line-numbers`):

```bash
sudo iptables -L INPUT --line-numbers
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p udp --dport 443 -j ACCEPT
sudo netfilter-persistent save
```

*(If rule 6 is not the `REJECT` rule on your image, adjust `6` so your `ACCEPT` rules sit immediately above the `REJECT all` line.)*

---

## 3. Set Up a Free DuckDNS Subdomain (Automatic HTTPS)

Caddy needs a domain name to issue a free Let's Encrypt TLS certificate automatically:

1. Go to [https://www.duckdns.org](https://www.duckdns.org) and sign in.
2. Create a subdomain (for example, `evidenceflow-demo`, giving `evidenceflow-demo.duckdns.org`).
3. Set its **current ip** to your Oracle VM's public IPv4 address and click **update ip**.
4. Verify DNS resolves from your laptop:
   ```bash
   nslookup evidenceflow-demo.duckdns.org
   ```
5. Put `DOMAIN=evidenceflow-demo.duckdns.org` into your server `.env` file in Step 6.

---

## 4. Install Docker & Docker Compose

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
newgrp docker
docker --version
docker compose version
```

---

## 5. Clone the Repository

```bash
git clone https://github.com/Pranav2119/EvidenceFlow.git
cd EvidenceFlow
```

---

## 6. Generate Production Secrets & Create `.env`

`APP_ENV=production` **strictly refuses to start** if any placeholder password (`evidenceflow_dev_secret`, `evidenceflow_app_secret`, `evidenceflow_graph_secret`, `evidenceflow_redis_secret`, `evidenceflow_redis_security_secret`, `evidenceflow_qdrant_secret`, `your_api_key_here`, or short keys `< 16` chars) remains configured.

Generate strong random secrets on the VM using `openssl rand`:

```bash
cp .env.example .env
chmod 600 .env

# Generate unique secrets (hex 24 bytes = 48 chars)
echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)"
echo "POSTGRES_APP_PASSWORD=$(openssl rand -hex 24)"
echo "QDRANT_API_KEY=$(openssl rand -hex 24)"
echo "NEO4J_PASSWORD=$(openssl rand -hex 24)"
echo "REDIS_PASSWORD=$(openssl rand -hex 24)"
echo "REDIS_SECURITY_PASSWORD=$(openssl rand -hex 24)"
echo "API_KEY=$(openssl rand -hex 32)"
echo "MCP_AUTH_SECRET=$(openssl rand -hex 32)"
```

Edit `.env` (`nano .env`) and set these production values using the generated secrets:
```env
APP_ENV=production
DEMO_MODE=true
DEMO_DAILY_QUERY_CAP=150
DOMAIN=evidenceflow-demo.duckdns.org
# Keep LOG_QUERY_TEXT unset or false in production so user questions are never logged
LOG_QUERY_TEXT=false

POSTGRES_PASSWORD=<generated>
POSTGRES_APP_PASSWORD=<generated>
QDRANT_API_KEY=<generated>
NEO4J_PASSWORD=<generated>
REDIS_PASSWORD=<generated>
REDIS_SECURITY_PASSWORD=<generated>
API_KEY=<generated>
MCP_AUTH_SECRET=<generated>

# Optional live Gemini synthesis (leave blank for deterministic offline fallback)
GEMINI_API_KEY=<your-google-ai-studio-key>
GEMINI_MODEL=gemini-3.5-flash-lite
```

---

## 7. Start the Stack & Prewarm Example Queries

```bash
docker compose up -d --wait
```

On first boot, `evidenceflow-app` runs PostgreSQL migrations, initializes the Neo4j schema, loads the pre-computed Qdrant hybrid vectors (`data/processed/chunks_fastembed_vectors.npz`), warms up all three ONNX models (dense, sparse, reranker), and runs one warm-up query before `/health` returns `200 OK`.

Optional: prewarm the built-in Streamlit example queries into Redis so first-click visitors get instant cached responses:
```bash
./scripts/prewarm.sh
```

Verify everything is healthy:
```bash
docker compose ps
curl -s http://127.0.0.1:8000/health
```

Open `https://<your-DOMAIN>` in a browser. Visiting `http://<your-DOMAIN>` automatically redirects to `https://`.

---

## 8. Memory Budget (< 8 GB), Backups & Downloading via `scp`

| Service | Container Limit | Notes |
| :--- | :---: | :--- |
| `app` (FastAPI + ONNX) | `2560m` | `cpus: 2.0`, FastEmbed BGE + BM25 + MiniLM |
| `neo4j` | `1536m` | Explicit `512m` initial/max heap + `256m` pagecache |
| `qdrant` | `1024m` | Native dense + sparse vector store |
| `postgres` | `768m` | Checkpoints, `turns`, `step_ledger`, `claim_audit` |
| `streamlit` | `512m` | Public demo UI (`DEMO_MODE=true`), internal network only |
| `redis` | `384m` | 5-layer scoped cache (`--maxmemory 256mb`) |
| `redis-security` | `192m` | Rate limits, budgets, daily demo cap, thread ownership (`--maxmemory 128mb`) |
| `backup` | `512m` | Daily `pg_dump` + `neo4j_data` archive (7-day retention) |
| `caddy` | `128m` | Automatic HTTPS reverse proxy (`80`/`443` -> `streamlit:8501`) |
| **Total Ceiling** | **7616m (~7.44 GiB)** | Leaves ~4.5 GiB headroom on a 12 GB VM |

Trigger a manual backup anytime:
```bash
docker compose run --rm backup --once
```

### Downloading Backups with `scp`
Backups live inside the `evidenceflow_backup_data` Docker volume (`/backups/postgres` and `/backups/neo4j`). Copy them to a staging archive on the VM, then pull them to your local machine with `scp`:

```bash
# On the Oracle VM: package backups from the backup container
docker compose cp backup:/backups ./backups-snapshot
tar -czf ~/evidenceflow-backups-$(date +%F).tar.gz ./backups-snapshot
rm -rf ./backups-snapshot

# On your local machine (PowerShell or bash): download via scp
scp -i ~/.ssh/oracle_arm_key ubuntu@<VM_PUBLIC_IP>:~/evidenceflow-backups-*.tar.gz ./
```
