# Security and privacy

DeepGuard is an experimental media-analysis tool, not a guarantee of authenticity. Never treat its scores as sole evidence against a person.

- Use synthetic or consented media; do not upload confidential or personal files to a shared deployment.
- Audio and video processing can create temporary files. Use local testing and appropriate storage protections.
- Obtain model weights from trusted, authorized sources; do not load arbitrary model files.
- For production, require authentication, restrictive networking, rate limits, request-body limits at the proxy, isolated decoders, resource limits and dependency review. Application upload limits do not replace ingress controls.
- Prediction scores, visual explanations and exported reports may reveal private information. Do not share them without consent.
- Report vulnerabilities privately through a verified contact channel with the repository owner. Include a sanitized reproduction and avoid posting private media or exploitable details publicly. No dedicated response SLA is established.
