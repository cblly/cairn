# Security

Cairn is alpha software. Neither the contracts nor the cryptography has been independently audited. Do not use it with real funds or sensitive data.

Please report vulnerabilities privately through the repository's "Report a vulnerability" button, not in a public issue.

What the design does and does not protect against is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#what-this-does-not-protect-against).

Before any deployment that holds value, at minimum:

- have the contracts and `src/cairn/privacy/` independently audited;
- give the admin role to a multisig, and the witness, arbiter and guardian roles to independent people; the deploy script refuses to give two of them to the same address;
- take legal advice on token issuance, paying contributors and data protection where you operate.
