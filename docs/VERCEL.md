# Vercel trial deployment

This config is a best-effort free-tier deployment path for a short demo, not a
production setup. Vercel runs the FastAPI app as a serverless function; the
React build is produced during deployment.

## Deploy from GitHub

1. Import this repository into Vercel and set the project root to the repository
   root.
2. Set `DEMO_AUTH_USERNAME` and `DEMO_AUTH_PASSWORD` in Vercel's project
   environment variables. Use a unique password. Do not put credentials in
   source files or commit `.env`.
3. Deploy. The app opens at the Vercel URL and asks for those credentials.

The Hobby plan has a 2 GB maximum function memory and a 300-second maximum
duration. The gaze session uses a WebSocket and may be interrupted at the
function duration limit. PyTorch, OpenCV, MediaPipe, and model downloads may
also exceed function memory, package-size, or cold-start limits; a successful
build does not guarantee every model can run.

The current full application cannot be deployed on Vercel's standard function
size limit: its CPU-only Python dependency bundle measured about 2.1 GB, while
the standard limit is 500 MB. Host the inference API on a service that supports
the required dependencies, or use an eligible large-function plan before
restarting this deployment.

## Data and files

Vercel functions can write only to temporary `/tmp` storage. The SQLite
analysis database and downloaded gaze-model caches are placed there, so they
are per-instance and can disappear when a function stops or scales down.
History is not reliable or durable on this setup. Use a separate persistent
database and object storage if analyses must survive.

## WebSocket and media behavior

Vercel supports WebSockets for Python ASGI functions, but a function can stop
after its configured maximum duration. Unlike the Zoom clone, this app sends
camera frames to the server for gaze inference; it is more compute- and
bandwidth-intensive than WebRTC peer-to-peer media signaling.

For a reliable long-running service, use the Docker VPS setup instead.
