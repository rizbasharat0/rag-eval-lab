# Deployment Guide

All services are deployed through the GitHub Actions pipeline to Kubernetes on AWS.

## Pipeline stages

A merge to main runs unit tests, builds a container image and pushes it to ECR. The image is deployed to staging automatically. Promotion to production requires a green staging smoke test and one approval from a code owner.

## Canary releases

Production deploys start as a canary that receives 5 percent of traffic for 15 minutes. If the canary error rate exceeds the baseline by more than 1 percentage point, Argo Rollouts aborts the release and shifts traffic back automatically.

## Deploy freezes

There is no production deploy after 16:00 on Fridays, and a full code freeze runs from December 24 to January 2. Emergency fixes during a freeze need approval from the incident commander or the head of platform.

## Database migrations

Schema migrations must be backward compatible with the previous release. Use the expand and contract pattern: add new columns first, backfill in a background job, switch reads, and only drop old columns in a later release. Migrations that lock a table with more than one million rows must run outside peak hours.

## Rollbacks

To roll back, run the rollback workflow with the previous image tag. A rollback takes about four minutes end to end.
