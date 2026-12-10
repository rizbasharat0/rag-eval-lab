# Incident Response Runbook

This runbook describes how the Northwind platform team handles production incidents. It applies to every service that serves customer traffic.

## Severity levels

SEV1 means a full outage or data loss affecting all customers; the incident commander must page the VP of Engineering within 10 minutes. SEV2 means a major feature is degraded for a large share of customers, such as checkout latency above 5 seconds. SEV3 is a minor issue with a workaround and can wait for business hours.

## Declaring an incident

Anyone can declare an incident by typing /incident in the #ops Slack channel. The bot opens a dedicated channel, starts a Zoom bridge and creates a timeline document. The first responder becomes incident commander until they hand the role over explicitly.

## Roles

The incident commander coordinates the response and makes decisions but does not debug. The communications lead posts customer-facing updates on the status page every 30 minutes for SEV1 and every hour for SEV2. The operations lead does the hands-on investigation and mitigation.

## Mitigation first

Restore service before finding the root cause. Rolling back the last deploy is the default first mitigation when an incident starts within two hours of a release. Feature flags should be turned off before code is reverted, because flag changes take effect in under a minute.

## Postmortems

Every SEV1 and SEV2 incident needs a blameless postmortem published within five business days. The postmortem lists the timeline, the impact in customer minutes, contributing factors and action items with owners. Action items are tracked in the RELIABILITY Jira project and reviewed in the weekly ops review.
