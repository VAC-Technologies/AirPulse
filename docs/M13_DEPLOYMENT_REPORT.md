\# AirPulse – M13 Deployment and Production Validation



\*\*Project:\*\* Hyperlocal Air Quality and Urban Micro-Climate Nowcasting Platform  

\*\*Tagline:\*\* Predicting tomorrow's pollution risks, one neighbourhood at a time.  

\*\*Milestone:\*\* M13 – AWS Deployment and Production Validation  

\*\*Platform:\*\* Amazon Web Services (AWS) EC2  

\*\*Region:\*\* Mumbai (`ap-south-1`)  

\*\*Status:\*\* Operational – Academic Demonstration Ready



\---



\## 1. Overview



AirPulse is a hyperlocal air-quality monitoring and forecasting platform designed to provide neighbourhood-level PM2.5 insights across ten zones of Bengaluru.



The platform integrates data engineering, machine learning, model evaluation, governance and monitoring into a unified application.



During M13, AirPulse was deployed on AWS EC2 using Docker, Docker Compose and Nginx. Application health, forecasting functionality, database integrity and container recovery were verified.



\*\*Live Dashboard:\*\* http://3.110.33.132



\## 2. Technology Stack



| Component | Technology |

|---|---|

| Backend | Python, FastAPI |

| Frontend | Streamlit |

| Database | SQLite |

| Data Architecture | Medallion Architecture |

| Data Sources | OpenAQ v3, Open-Meteo |

| Machine Learning | Scikit-learn |

| Experiment Tracking | MLflow |

| Data Processing | Pandas, NumPy |

| Model Monitoring | PSI-based drift monitoring |

| Containerization | Docker, Docker Compose |

| Reverse Proxy | Nginx |

| Cloud Platform | AWS EC2 |

| Version Control | Git, GitHub |



\## 3. Deployment Architecture



```text

&#x20;            Users / Web Browser

&#x20;                     |

&#x20;                     v

&#x20;              Nginx Reverse Proxy

&#x20;                     |

&#x20;                     v

&#x20;             Streamlit Frontend

&#x20;               Docker Container

&#x20;                     |

&#x20;                     v

&#x20;              FastAPI Backend

&#x20;               Docker Container

&#x20;                     |

&#x20;                     v

&#x20;                SQLite DB

&#x20;                     |

&#x20;         --------------------------

&#x20;         |            |           |

&#x20;       Models       MLflow     Gold Data

```



The application uses persistent host directories for its database, model artifacts, MLflow files and application data.



Both application containers use the Docker restart policy `unless-stopped`.



\## 4. AWS Deployment Configuration



| Configuration | Value |

|---|---|

| Cloud Provider | AWS |

| Compute Service | EC2 |

| Instance Type | m7i-flex.large |

| vCPUs | 2 |

| Memory | 8 GiB |

| Operating System | Ubuntu 26.04 LTS |

| Region | ap-south-1 |

| Storage | 20 GiB gp3 |

| Web Server | Nginx |



Nginx provides public HTTP access and forwards requests to the Streamlit frontend. The backend and frontend application ports are bound to localhost on the host.



\## 5. Application Validation



\### Backend



The FastAPI health endpoint was tested successfully.



Endpoint: `/health`



Response:



```json

{

&#x20; "status": "healthy",

&#x20; "application": "AirPulse",

&#x20; "version": "0.1.0"

}

```



\### Frontend



The public dashboard was tested through Nginx.



\*\*Result:\*\* HTTP 200 OK.



Both Docker containers reported healthy status after deployment.



\## 6. Machine Learning and Model Governance



AirPulse maintains two separate forecasting sources:



\- `ground\_observation`: Measured observations collected through OpenAQ.

\- `model\_forecast`: Forecast data obtained from Open-Meteo.



These sources are evaluated independently.



\### Production-Eligible Model



\*\*Source:\*\* Model Forecast (Open-Meteo AQ)  

\*\*Algorithm:\*\* Random Forest



| Metric | Validation | Test |

|---|---:|---:|

| MAE | 6.3512 | 3.0693 |

| RMSE | 9.4216 | 3.7775 |

| R² | 0.6231 | 0.5951 |



Governance results:



\- Status: `validated\_production`

\- Production eligible: Yes

\- Zone coverage: 10/10

\- Artifact version: `v20261212T151136Z\_313e465d`



\### Ground Observation Model



\*\*Algorithm:\*\* Random Forest



\- Status: `early\_pilot`

\- Pilot eligible: Yes

\- Production eligible: No

\- Zone coverage: 9/10

\- Whitefield: Insufficient ground observation coverage.



The ground-observation model remains restricted to evaluation-only use.



This demonstrates the platform's fail-closed model governance approach.



\## 7. Database Backup and Integrity



A SQLite backup was created using Python's online backup API.



| Property | Result |

|---|---|

| Backup Created | Yes |

| Backup Integrity | `ok` |

| Database Integrity | `ok` |

| Journal Mode | WAL |

| Backup Size | Approximately 90 MiB |

| File Permissions | Restricted |



The backup was independently verified using SQLite's `PRAGMA integrity\_check`.



\*\*Note:\*\* The backup is currently stored on the same EC2 disk. Off-instance backup storage remains a future improvement.



\## 8. Docker Restart and Recovery Test



A controlled restart was performed using:



```bash

docker compose restart backend frontend

```



Post-restart verification:



| Test | Result |

|---|---|

| Backend container | Healthy |

| Frontend container | Healthy |

| Backend health endpoint | Successful |

| Nginx frontend response | HTTP 200 |

| Database integrity | `ok` |

| Restart policy | `unless-stopped` |



Both services recovered successfully without database restoration, source-code changes or model retraining.



This validates controlled container restart recovery, not full EC2 disaster recovery.



\## 9. Security and Network Configuration



| Port | Service | Configuration |

|---|---|---|

| 22 | SSH | Restricted source access |

| 80 | Nginx HTTP | Public |

| 443 | HTTPS | Not configured |

| 8000 | FastAPI | Localhost only |

| 8501 | Streamlit | Localhost only |



The application currently uses HTTP because a custom domain was not available for TLS configuration.



The deployment is intended for academic demonstration and is not yet fully security-hardened for general public production use.



\## 10. Current Limitations



1\. HTTPS and custom domain configuration are pending.

2\. Automated OpenAQ and Open-Meteo ingestion are not running on EC2.

3\. The deployed application currently uses a copied dataset and trained model artifacts.

4\. Database backups are stored on the same EC2 disk.

5\. Automated production monitoring schedules are not configured on EC2.

6\. Full EC2 disaster-recovery testing remains pending.



\## 11. Future Enhancements



\- Configure a custom domain and HTTPS using Let's Encrypt.

\- Automate periodic OpenAQ and Open-Meteo ingestion.

\- Store database backups in Amazon S3.

\- Configure automated monitoring and alert notifications.

\- Establish disaster-recovery procedures.

\- Introduce recurring model evaluation and retraining workflows.



\## 12. M13 Acceptance Summary



| Acceptance Area | Status |

|---|---|

| AWS EC2 provisioning | Completed |

| Docker deployment | Completed |

| Nginx reverse proxy | Verified |

| Backend deployment | Verified |

| Frontend deployment | Verified |

| Forecasting functionality | Verified |

| Model governance | Verified |

| Database integrity | Verified |

| SQLite backup | Created and verified |

| Docker restart recovery | Verified |

| HTTPS | Deferred |

| Automated live ingestion | Deferred |

| Off-instance backup | Pending |



\## 13. Conclusion



AirPulse has been successfully deployed on AWS EC2 and has passed its key application, forecasting, database-integrity and container-recovery checks.



The deployment demonstrates the integration of data engineering, machine learning, model governance and cloud deployment into a unified hyperlocal air-quality forecasting platform.



The application is operational and suitable for the planned academic demonstration. Further production-hardening activities are documented as future enhancements.



\*\*Final Deployment Status:\*\* Operational – Academic Demonstration Ready.



