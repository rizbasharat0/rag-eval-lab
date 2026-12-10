# Security Practices

## Access

Production access is granted through short-lived credentials from AWS IAM Identity Center and expires after eight hours. Nobody has standing write access to production databases; break-glass access is logged and reviewed the next business day.

## Secrets

Secrets live in AWS Secrets Manager and are injected at runtime. Secrets must never be committed to Git; a pre-commit hook and GitHub secret scanning both block known key formats. Database passwords rotate every 90 days automatically.

## Dependencies

Dependabot opens pull requests for vulnerable dependencies. Critical vulnerabilities must be patched within 7 days, high within 30 days.

## Reporting

Suspected security incidents are reported to security@northwind.example or through the /security command in Slack, and are always treated as at least SEV2 until triaged.
