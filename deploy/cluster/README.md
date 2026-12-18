# Cluster setup

The `dispatcher.k8s` deployment target for `singlomers-web` has been retired (see `designs/web-runtime.org`, open question 29).

`singlomers-web` deploys exclusively on GKE via `deploy/gke/gke.sh`, `deploy/gke/cnpg-cluster.yaml`, and `deploy/gke/web.sh`.
This directory retains only `arc-runners.yaml` for the GitHub Actions ARC runner scale set.
