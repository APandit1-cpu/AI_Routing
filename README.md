# Switchyard · AI Router

Preview a model recommendation without an account or API key. Select a different family or model before sending. Connect one Vercel AI Gateway key across the catalog, a direct provider key, or an OpenCode Zen key. Gateway and compatible chat endpoints stream text. Native Anthropic and Gemini return complete replies.

## Local development

Use Python 3.10 or newer. From the repository root run:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Open [the app locally](http://localhost:5050). Run `python3 evaluate.py` for a seeded, per-family holdout on the labeled prompt set. It measures agreement with those labels and local routing time. Measuring answer quality and actual spend requires paid provider calls.

## Routing

`prompts.csv` supplies labeled examples for all eight families. The router combines weighted word overlap with task terms, document length, available connections and the selected preference. Light favors the general-purpose Flash route and selects a smaller model where configured. Scores are relative match weights. The approved gateway IDs live in `routes.json`. The service intersects these with the [gateway catalog](https://ai-gateway.vercel.sh/v1/models) hourly and falls back to its last catalog or the bundled list while offline. Existing direct and Zen choices live in `providers.py`. The old PyTorch artifacts remain available for historical experiments and are excluded from the production build.

## Existing Linux server

The production setup uses Docker Compose behind the server’s Nginx. Gunicorn serves on loopback via Docker’s published port. Enable the Docker service at boot. The restart policy brings the app back after a reboot or process exit. The computer visitors use to access the app can be anywhere.

1. Copy or check out this revision on the server. Install Docker Engine with the Compose plugin and ensure Nginx is running. Identify the active virtual host and upstream port with `sudo nginx -T`.
2. Start alongside the existing app on an unused loopback port and check the candidate locally:

   ```sh
   ROUTER_HOST_PORT=5051 docker compose up -d --build
   curl --fail http://127.0.0.1:5051/health
   ```

   Keep the same port setting for subsequent deployments, for example in the checkout’s Compose `.env`. The default port is 5050.
3. Back up the active Nginx configuration. Merge the request limits and proxy locations from `nginx/ai.coinagg.com.conf` into the existing virtual host, pointing both upstream locations to the candidate port. Place the two `limit_req_zone` directives in the Nginx `http` context. Preserve any existing HTTPS and ACME configuration. Check with `sudo nginx -t`, then reload Nginx.
4. Check certificate ownership with `sudo certbot certificates` if using Certbot. Renew the domain’s existing certificate with its configured issuer. For a new Certbot-managed setup, point the domain at the server, allow public HTTP and HTTPS, and run `sudo certbot --nginx -d ai.coinagg.com`. Verify automatic renewal with `sudo certbot renew --dry-run` and check the renewal timer. Other certificate managers should use their own renewal path.
5. Verify `curl --fail https://ai.coinagg.com/health` from outside the server and preview a sample prompt through the public page. Check service state with `docker compose ps` and recent errors with `docker compose logs --tail 100 router`. To roll back a staged cutover, restore the old Nginx upstream and reload after a successful config check.

## Privacy and usage

Route previews send your prompt to this app’s server for local classification. Sending a chat forwards your key, prompt, and up to 16 recent messages (bounded by size) to the selected service. The server does not save chat content or credentials. Keys live in memory and clear on reload. Up to 30 conversations are kept in browser session storage for this tab, subject to the browser storage limit. On first visit after upgrading, the page imports keys from the old browser settings into memory and removes the old stored copies. Replies are rendered as text. Public deployments should use HTTPS.

The default deployment uses visitors’ keys. For a private installation you can explicitly enable shared server credentials with `ALLOW_SERVER_KEYS=1` and the matching provider variable from `providers.py`, `AI_GATEWAY_API_KEY`, or `OPENCODE_API_KEY`. Anyone with access to that installation can use those credentials. The supplied public Compose service does not pass them through. Set spending limits in the billing account for keys you share.
