# Docker VPS deployment

The production Compose setup puts Caddy in front of the app. Caddy obtains and
renews HTTPS certificates automatically, which is required for browser webcam
access. Basic authentication keeps the demo private. The app and its saved
analyses are shared by everyone who can sign in; it does not have individual
accounts or per-user data separation, so do not use it for sensitive data or
invite untrusted users.

## Requirements

- A Linux VPS with Docker Engine and the Docker Compose plugin.
- A domain name with DNS A/AAAA records pointing to the VPS.
- Inbound TCP ports 80 and 443 open in the VPS firewall. UDP 443 is optional
  (HTTP/3).
- At least 2 CPU cores and 3 GB RAM; the gaze and detector models run on CPU.

## Configure and start

Clone the repository on the VPS and create a private environment file:

```sh
cp .env.example .env
```

Set `PUBLIC_DOMAIN` to the domain name, add the Groq key if the chat assistant
is needed, and generate a password hash:

```sh
docker run --rm -it caddy:2 caddy hash-password
```

Put the resulting hash in `.env` as a single-quoted value, for example
`APP_PASSWORD_HASH='$2a$14$...'`, and set `APP_USERNAME` to the login name.
Keep `.env` private; it is excluded from Docker build contexts and Git.

Start the app and HTTPS proxy:

```sh
docker compose -f docker-compose.prod.yml up -d --build
```

Open `https://<PUBLIC_DOMAIN>` and sign in with the configured basic-auth
credentials. The `analyses`, model-cache, and Caddy certificate volumes persist
across container restarts. Back up the `analyses` volume if its history matters.

To update after pulling repository changes:

```sh
docker compose -f docker-compose.prod.yml up -d --build
```

To stop without removing saved data:

```sh
docker compose -f docker-compose.prod.yml down
```

Do not use `docker compose down -v` unless you intend to delete the saved
analyses, model downloads, and TLS certificates.

## Temporary free demo from a Windows computer

For a short demo, the app can be exposed through a Cloudflare Quick Tunnel.
This is not permanent hosting: the computer must stay on, the tunnel URL changes
when it is restarted, and local analyses remain on that computer.

1. In `.env`, set both `DEMO_AUTH_USERNAME` and a new, unique
   `DEMO_AUTH_PASSWORD`. Do not reuse your Groq key or an account password.
2. Start the app locally with `scripts\start_windows.bat` and confirm
   `http://localhost:8001` works.
3. Install `cloudflared`, then run `cloudflared tunnel --url http://localhost:8001`.
4. Open the generated `https://...trycloudflare.com` link and sign in using the
   demo username and password.

Stop the tunnel with Ctrl+C as soon as the demo is over. Do not share the link
or password publicly. The health endpoint is left accessible for service
checks; all other HTTP routes and the live-gaze WebSocket require the password.
