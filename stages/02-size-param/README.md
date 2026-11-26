# Этап 2. Параметризованный инференс (inference-api:v2.0)

`GET /infer?size=sentence|paragraph|text` (по умолчанию `sentence`), другие значения дают 422.

```bash
cd stages/02-size-param/app
docker build -t inference-api:v2.0 .
kubectl apply -f ../k8s/deployment.yaml          # image: inference-api:v2.0
kubectl rollout history deployment inference-api -n ml-inference-student01
curl "http://localhost/infer?size=paragraph"
```
