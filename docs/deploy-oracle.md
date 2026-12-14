# Deploying EvidenceFlow AI on Oracle Cloud (ARM64, 2 OCPU, 12 GB RAM)

This guide deploys the full EvidenceFlow stack on an **Oracle Cloud Always Free Ampere ARM64 VM** (`VM.Standard.A1.Flex`, 2 OCPU, 12 GB RAM) with **Caddy automatic HTTPS**, **auto-prewarmed Redis cache**, **log rotation (`10m` x `3`)**, and **Streamlit** as the only public service.

> **Security model:** Only TCP ports **22** (SSH), **80** (HTTP redirect to HTTPS / ACME challenge), and **443** (HTTPS via Caddy) are opened to the internet. Caddy caps request bodies (`max_size 1MB`) and proxies **only** to `streamlit:8501`. FastAPI (`:8000`), `/metrics`, PostgreSQL, Qdrant, Neo4j, and Redis bind strictly to `127.0.0.1` or `evidenceflow-net` and are never reachable from the internet.

---

## Single Copy-Paste Deployment Checklist (In Order)

Follow these steps from top to bottom on a fresh **Ubuntu 24.04 (or 22.04) Minimal aarch64** Oracle VM (`VM.Standard.A1.Flex`, 2 OCPU, 12 GB RAM, 50+ GB boot volume):

### Console Prerequisite (Before SSH)
1. **Oracle VCN Security List:** Allow **only** public ingress TCP `22` (SSH), TCP `80` (HTTP redirect + Let's Encrypt HTTP-01), and TCP/UDP `443` (HTTPS). Do **not** open `5432`, `6333`, `6379`, `6380`, `7474`, `7687`, `8000`, or `8501`.
2. **Free DuckDNS Domain:** Create a subdomain at [https://www.duckdns.org](https://www.duckdns.org) (e.g., `evidenceflow-demo.duckdns.org`), point it to your VM's public IPv4 address, and click **update ip**.

### Copy-Paste Block 1 — Host Firewall (`iptables`) + Docker Install + Repo Clone
Run on the Oracle VM after SSH login (`ssh -i ~/.ssh/oracle_arm_key ubuntu@<VM_PUBLIC_IP>`):

```bash
# 1. Open ports 80 and 443 above OCI's default REJECT rule (check rule numbers if INPUT 6 is not REJECT)
sudo iptables -L INPUT --line-numbers
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p udp --dport 443 -j ACCEPT
sudo netfilter-persistent save

# 2. Install Docker & Docker Compose
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"
newgrp docker <<'EONG'
docker --version
docker compose version

# 3. Clone repository
git clone https://github.com/Pranav2119/EvidenceFlow.git
cd EvidenceFlow

# 4. Create hardened .env with generated secrets (APP_ENV=production refuses placeholders)
cp .env.example .env
chmod 600 .env
sed -i "s/^APP_ENV=.*/APP_ENV=production/" .env
sed -i "s/^POSTGRES_PASSWORD=.*/POSTGRES_PASSWORD=$(openssl rand -hex 24)/" .env
sed -i "s/^POSTGRES_APP_PASSWORD=.*/POSTGRES_APP_PASSWORD=$(openssl rand -hex 24)/" .env
sed -i "s/^QDRANT_API_KEY=.*/QDRANT_API_KEY=$(openssl rand -hex 24)/" .env
sed -i "s/^NEO4J_PASSWORD=.*/NEO4J_PASSWORD=$(openssl rand -hex 24)/" .env
sed -i "s/^REDIS_PASSWORD=.*/REDIS_PASSWORD=$(openssl rand -hex 24)/" .env
sed -i "s/^REDIS_SECURITY_PASSWORD=.*/REDIS_SECURITY_PASSWORD=$(openssl rand -hex 24)/" .env
sed -i "s/^API_KEY=.*/API_KEY=$(openssl rand -hex 32)/" .env
{
  echo "MCP_AUTH_SECRET=$(openssl rand -hex 32)"
  echo "LOG_QUERY_TEXT=false"
} >> .env
EONG
```

### Copy-Paste Block 2 — Set Your Domain, Gemini Key & Free-Tier Caps in `.env`
Replace the two placeholders below and run inside `~/EvidenceFlow`:

```bash
cd ~/EvidenceFlow

# Replace with your DuckDNS subdomain and Google AI Studio key (leave GEMINI_API_KEY blank for offline fallback)
export MY_DOMAIN="evidenceflow-demo.duckdns.org"
export MY_GEMINI_KEY="your-google-ai-studio-key"

sed -i "s/^DOMAIN=.*/DOMAIN=${MY_DOMAIN}/" .env
sed -i "s|^GEMINI_API_KEY=.*|GEMINI_API_KEY=${MY_GEMINI_KEY}|" .env
sed -i "s/^GEMINI_MODEL=.*/GEMINI_MODEL=gemini-3.5-flash-lite/" .env
sed -i "s/^DEMO_MODE=.*/DEMO_MODE=true/" .env
sed -i "s/^DEMO_DAILY_QUERY_CAP=.*/DEMO_DAILY_QUERY_CAP=100/" .env
sed -i "s/^DEMO_DAILY_GEMINI_CALL_CAP=.*/DEMO_DAILY_GEMINI_CALL_CAP=200/" .env
```

### Copy-Paste Block 3 — Build, Start, Auto-Prewarm & Verify
```bash
cd ~/EvidenceFlow

# Builds app image, runs migrations/schema/Qdrant load, warms ONNX models, starts UI + Caddy,
# and runs one-shot `prewarm` (checks /v1/cache/probe first on restarts so cached answers spend 0 quota).
docker compose up -d --wait postgres qdrant neo4j redis redis-security app streamlit caddy backup
docker compose up --exit-code-from prewarm prewarm

# Verify services, one-shot prewarm exit status, and API readiness
docker compose ps -a
docker compose logs --tail 20 prewarm
curl -fsS http://127.0.0.1:8000/health
```

Open `https://<your-DOMAIN>` in a browser (`http://<your-DOMAIN>` redirects automatically to HTTPS).

---

## Safe Free-Tier Cap Guidance

- A single uncached query makes **1** Gemini call (`answer_writer`), or up to **3** logical calls on comparative/contested queries (`contradiction_analyst` + `answer_writer` + `l2_judge`). With `LLM_MAX_RETRIES=2` (up to 3 HTTP attempts per call), worst-case consumption at the default `DEMO_DAILY_QUERY_CAP=150` is **450 logical calls/day** (or up to **1,350 HTTP attempts/day**).
- Both `DEMO_DAILY_QUERY_CAP` and `DEMO_DAILY_GEMINI_CALL_CAP` are stored in non-evicting `redis-security`. For the Google AI Studio free tier, **safe recommended values are `DEMO_DAILY_QUERY_CAP=100` and `DEMO_DAILY_GEMINI_CALL_CAP=200`** (already applied in Block 2 above).
- Cached answers bypass Gemini completely and **continue returning `200 OK`** even after either daily cap is reached.

---

## Memory Budget (< 8 GB), Log Rotation & Backups

| Service | Container Limit | Log Rotation | Notes |
| :--- | :---: | :---: | :--- |
| `app` (FastAPI + ONNX) | `2560m` | `10m` x `3` | `cpus: 2.0`, FastEmbed BGE + BM25 + MiniLM |
| `neo4j` | `1536m` | `10m` x `3` | Explicit `512m` initial/max heap + `256m` pagecache |
| `qdrant` | `1024m` | `10m` x `3` | Native dense + sparse vector store |
| `postgres` | `768m` | `10m` x `3` | Checkpoints, `turns`, `step_ledger`, `claim_audit` |
| `streamlit` | `512m` | `10m` x `3` | Public demo UI (`DEMO_MODE=true`), internal network only |
| `redis` | `384m` | `10m` x `3` | 5-layer scoped cache (`--maxmemory 256mb`, AOF persistence) |
| `redis-security` | `192m` | `10m` x `3` | Rate limits, budgets, daily query & Gemini call caps, thread ownership (`noeviction`) |
| `backup` | `512m` | `10m` x `3` | Daily `pg_dump` + `neo4j_data` archive (7-day retention) |
| `caddy` | `128m` | `10m` x `3` | Automatic HTTPS reverse proxy (`80`/`443` -> `streamlit:8501`, `max_size 1MB`) |
| `prewarm` (one-shot) | `128m` | `10m` x `3` | Exits after warming uncached example queries (`restart: "no"`) |
| **Total Ceiling** | **7744m (~7.56 GiB)** | — | **7616m** steady-state after `prewarm` exits; >4 GiB headroom on 12 GB VM |

### Trigger a Manual Backup & Download via `scp`

```bash
# On the Oracle VM: run manual backup + stage snapshot archive
cd ~/EvidenceFlow
docker compose run --rm backup --once
docker compose cp backup:/backups ./backups-snapshot
tar -czf ~/evidenceflow-backups-$(date +%F).tar.gz ./backups-snapshot
rm -rf ./backups-snapshot
```

```bash
# On your local machine (PowerShell or bash): download via scp
scp -i ~/.ssh/oracle_arm_key ubuntu@<VM_PUBLIC_IP>:~/evidenceflow-backups-*.tar.gz ./
```
