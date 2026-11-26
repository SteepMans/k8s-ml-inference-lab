# Этап 3. Вариант A: Титаник, классификация (inference-api:v3.0)

Модель LogisticRegression, целевая `Survived`, признаки `Pclass, Sex, Age, SibSp, Parch, Fare`
(Age: пропуски медианой, Sex: `pd.get_dummies`). Отложенная выборка 20 %: accuracy 0.804, ROC AUC 0.852.

```bash
cd stages/03-titanic
pip install -r app/requirements.txt
python train.py                                   # data/titanic.csv -> app/model.pkl
cd app && docker build -t inference-api:v3.0 .
kubectl apply -f ../k8s/deployment.yaml           # image: inference-api:v3.0, readinessProbe /health
curl -X POST http://localhost/predict -H "Content-Type: application/json" \
     -d '{"Pclass":3,"Sex":"male","Age":20,"SibSp":0,"Parch":0,"Fare":7.25}'
# {"model_version":"v3.0","variant":"titanic","survival_probability":0.1419,"survived":false}
```

Контракт: `POST /predict` (JSON, поле `Age` можно не передавать), `GET /health` для readinessProbe.
Датасет: `data/titanic.csv` (891 строка, train-часть Kaggle Titanic).
