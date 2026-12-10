# Monitoring and Alerting Standards

Every production service must ship metrics, logs and traces to New Relic.

## Golden signals

Each service dashboard shows the four golden signals: latency, traffic, errors and saturation. Latency is measured at the 95th and 99th percentile, never as an average.

## Service level objectives

Customer-facing APIs target 99.9 percent availability over a rolling 28-day window, which allows roughly 40 minutes of downtime. The checkout API has a stricter target of 99.95 percent. When more than half of the monthly error budget is burned, feature work on that service pauses until reliability work is done.

## Alert design

Alerts page a human only when customer impact is happening or imminent. Use burn-rate alerts on SLOs rather than static thresholds on CPU. Every paging alert must link to a runbook. Warnings that need no immediate action go to Slack, not PagerDuty.

## NRQL conventions

Queries saved to shared dashboards must use a SINCE clause and a FACET on appName where several services report the same metric. Avoid SELECT * in dashboards because it is slow and costly.

## Logging

Logs are structured JSON with a trace_id field so they can be joined to distributed traces. Personally identifiable information such as phone numbers and card numbers must be masked before logs leave the service.
