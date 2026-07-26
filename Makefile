.PHONY: vm-size cluster-build cluster-up cluster-down shell sinfo scaling elastic logs clean

COMPOSE := docker compose -f cluster/slurm/docker-compose.yml

vm-size:         ## resize the Colima VM — the default 2 CPU / 4 GB cannot host 3 workers
	colima stop
	colima start --cpu 6 --memory 10 --disk 60

cluster-build:   ## build the Slurm image (installs torch — first build is slow)
	$(COMPOSE) build

cluster-up:      ## start slurmctld + 3 workers
	$(COMPOSE) up -d
	@echo "waiting for nodes to register..."
	@for i in $$(seq 1 30); do \
	  docker exec slurmctld sinfo -h 2>/dev/null | grep -q idle && break || sleep 2; \
	done
	@docker exec slurmctld sinfo || true

cluster-down:
	$(COMPOSE) down -v

shell:           ## exec into the controller — this is where you sbatch from
	docker exec -it slurmctld bash

sinfo:           ## partition and node state
	docker exec slurmctld sinfo -Nel

scaling:         ## the headline demo: DDP at 1, 2 and 3 nodes -> scaling table
	docker exec slurmctld bash /jobs/scaling.sh

elastic:         ## kill a worker mid-run and show what the scheduler does about it
	docker exec slurmctld bash /jobs/elastic_demo.sh

logs:            ## tail the most recent job output
	docker exec slurmctld bash -c 'tail -f $$(ls -t /shared/slurm-*.out | head -1)'

clean:
	docker exec slurmctld bash -c 'rm -f /shared/slurm-*.out /shared/results/*.json' || true

# ---- Kubernetes side -------------------------------------------------------

.PHONY: k8s-up k8s-down k8s-monitoring grafana k8s-status

k8s-up:          ## multi-node kind cluster (single-node can't demonstrate scheduling)
	kind create cluster --config cluster/k8s/kind-config.yaml
	kubectl cluster-info --context kind-lab

k8s-monitoring:  ## Prometheus + Grafana, trimmed to fit a laptop VM
	helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
	helm repo update
	helm upgrade --install monitoring prometheus-community/kube-prometheus-stack \
		--namespace monitoring --create-namespace \
		--values cluster/k8s/monitoring-values.yaml --wait --timeout 10m

grafana:         ## http://localhost:30300  (admin / lab)
	@echo "Grafana: http://localhost:30300  user=admin password=lab"
	@kubectl -n monitoring get svc monitoring-grafana

k8s-status:
	kubectl get nodes -o wide
	kubectl -n monitoring get pods

k8s-down:
	kind delete cluster --name lab
