# Results

Real output from running `python main.py` locally (scikit-learn/XGBoost, fixed random seed 42). Re-running may give slightly different numbers with different library versions.

```text
Dataset shape: (20640, 8)
               count         mean  ...          75%           max
MedInc       20640.0     3.870671  ...     4.743250     15.000100
HouseAge     20640.0    28.639486  ...    37.000000     52.000000
AveRooms     20640.0     5.429000  ...     6.052381    141.909091
AveBedrms    20640.0     1.096675  ...     1.099526     34.066667
Population   20640.0  1425.476744  ...  1725.000000  35682.000000
AveOccup     20640.0     3.070655  ...     3.282261   1243.333333
Latitude     20640.0    35.631861  ...    37.710000     41.950000
Longitude    20640.0  -119.569704  ...  -118.010000   -114.310000
MedHouseVal  20640.0     2.068558  ...     2.647250      5.000010

[9 rows x 8 columns]
| Model                            |     R2 |    MAE |    MSE |   RMSE |
|:---------------------------------|-------:|-------:|-------:|-------:|
| XGBoost                          | 0.8158 | 0.3310 | 0.2413 | 0.4913 |
| Random Forest                    | 0.8063 | 0.3267 | 0.2538 | 0.5038 |
| MLP Neural Network               | 0.8015 | 0.3448 | 0.2601 | 0.5100 |
| Polynomial Regression (degree 2) | 0.6457 | 0.4670 | 0.4643 | 0.6814 |
| Linear Regression                | 0.5758 | 0.5332 | 0.5559 | 0.7456 |

Best model by R2: XGBoost
```
