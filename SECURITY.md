# Security Policy

## Scope

FINN is a research and educational library for numerically solving option-pricing
PDEs. It is **not** audited financial software and must not be relied upon for
trading, risk management, or regulatory reporting. "Security" here covers code
defects with a safety impact (e.g. unsafe deserialization of model checkpoints,
dependency vulnerabilities) and, by extension, **numerical-correctness defects**
that could cause materially wrong prices.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 1.1.x   | ✅        |
| < 1.1   | ❌        |

## Reporting a Vulnerability

Please do **not** open a public issue for a security-sensitive report.

- Preferred: open a [private security advisory](https://github.com/Vaibhavkkm/finn-option-pricing/security/advisories/new)
  via GitHub.
- Include: affected version/commit, a minimal reproduction, the impact, and any
  suggested fix.

You can expect an acknowledgement within a few days and a coordinated fix and
disclosure once a patch is available.

## Handling Model Files

`torch.load` can execute arbitrary code when loading untrusted checkpoints. Only
load `.pth` files you produced yourself or obtained from a trusted source, and
prefer `weights_only=True` where possible.
