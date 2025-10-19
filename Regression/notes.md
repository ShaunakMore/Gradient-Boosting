# 👉 Gradient Boosting for Regression

- This is a collection of multiple Machine learning models linked together. Each model improves over the mistakes made by the previous model.  
The number of models to be used is totally dependent on the programmer

- The first model in gradient boosing is always the mode of all values.  
Example - 
  | iq  | cgpa | salary |
  | --- | ---- | ---    | 
  | 90  | 8    | 3      | 
  | 100 | 7    | 4      | 
  | 110 | 6    | 8      | 
  | 120 | 9    | 6      | 
  | 80  | 5    | 3      | 
  
  For the given dataset the first model will always predict the salary as mean of all the given values of salary. 

  | iq  | cgpa | salary | prediction 1 |
  | --- | ---- | ---    |     ---      |
  | 90  | 8    | 3      |     4.8      |
  | 100 | 7    | 4      |     4.8      |
  | 110 | 6    | 8      |     4.8      |
  | 120 | 9    | 6      |     4.8      |
  | 80  | 5    | 3      |     4.8      |

- After model 1 we calculate the loss for the given data, this calculated with the formula `actual value - predicted value`, this loss is known as **psudo-residual loss**.

  | iq  | cgpa | salary | prediction 1 | residual 1 |
  | --- | ---- | ---    |     ---      |    ---     |
  | 90  | 8    | 3      |     4.8      |     -1.8   |
  | 100 | 7    | 4      |     4.8      |     -0.8   |
  | 110 | 6    | 8      |     4.8      |      3.2   |
  | 120 | 9    | 6      |     4.8      |      1.2   |
  | 80  | 5    | 3      |     4.8      |     -1.8   |

- Decision trees are mostly taken as the second model as they have been proved to be the most effective.  
**Important Note** - *The decision trees are trained to predict the loss from model 1 not the salary. Hence, the input given to the model 2 (Decision trees) is iq and cgpa as X, and residual 1 as Y.*

- Now we take train the decision tree and get it's predictions which are nothing but the predicted errors in the model 1's predictions. The predictions taken below are from an actual decision tree trained on the dataset however it has overfitted due to the small dataset.

  | iq  | cgpa | salary | prediction 1 | residual 1 | prediction 2 (Deci. trees)|
  | --- | ---- | ---    |     ---      |    ---     |           ---             |
  | 90  | 8    | 3      |     4.8      |     -1.8   |          -1.8             |
  | 100 | 7    | 4      |     4.8      |     -0.8   |          -0.8             |
  | 110 | 6    | 8      |     4.8      |      3.2   |           3.2             |
  | 120 | 9    | 6      |     4.8      |      1.2   |            1.2            |
  | 80  | 5    | 3      |     4.8      |     -1.8   |           -1.8            |

- Before adding the model no. 3 we can also get the salary predictions from just these 2 models with the formula -  
 **prediction** = Output<sub>model 1</sub> + lr * Output<sub>model 2</sub> , where lr = learning rate

- We now again calculate the **psudo-residual loss** which is `actual - predicted`, but here the predicted is calculated with the above formula, **prediction** = Output<sub>model 1</sub> + lr * Output<sub>model 2</sub> , where lr = learning rate

  | iq  | cgpa | salary | prediction 1 | residual 1 | prediction 2 (Deci. trees)| residual 2 |
  | --- | ---- | ---    |     ---      |    ---     |           ---             | ---        |
  | 90  | 8    | 3      |     4.8      |     -1.8   |          -1.8             |    -1.62   |
  | 100 | 7    | 4      |     4.8      |     -0.8   |          -0.8             |    -0.72   |
  | 110 | 6    | 8      |     4.8      |      3.2   |           3.2             |     2.88   |
  | 120 | 9    | 6      |     4.8      |      1.2   |            1.2            |     1.08   |
  | 80  | 5    | 3      |     4.8      |     -1.8   |           -1.8            |    -1.62   |

- Now for model 3 we again take decision trees and train then using iq and cgpa as X, and now we use residual 2 as Y.

- Using the trained decision tree we make predictions which are nothing but the errors.

- After model 3 we can get predictions as,  
**prediction** = Output<sub>model 1</sub> + lr * Output<sub>model 2</sub> + lr * Output<sub>model 3</sub> , where lr = learning rate

- We can continue this process and add more models and we observe that the psudo-residual loss value which is nothing but `actual - predicted` will slowly get closer to 0 as we add more models making the predictions more accurate.
  

# 👉 Maths behind Gradient Boosting

## Additive Modelling 

- Machine learning methodologies and algorithms are nothing but functions. They are algebric functions which try to fit a line across data points.  
For example - Linear Regression has a linear function to try and fit a line across the given data points. 

- Complex data and problems require complex functions to fit data points.

- Additive modelling is nothing but breaking down complex functions as a combination of various much simpler and less complex functions. So, instead of using a single complex function we use add various simple functions to solve the said complex problem.

## Algorithm of Gradient Boosting (Regression)

### **Step 1 :**  
  - Initialize $f_0$ as $$ f_0 = \arg\min_{\lambda} \sum_{i=1}^{n} \text{Loss}(y_i, \lambda)$$ $\arg\min_{\lambda}$ means the value of lambda for which $\sum_{i=1}^{n} \text{Loss}(y_i,\lambda)$ value is minimum. We can get this by just differentiating formula of $f_0$ with respect to $\lambda$.  
  When we do this we get the value of lambda as the mean of all the values of y (only when loss is least squared error loss). Hence when we take the loss as least squared error we take $f_0$ i.e. the first function for gradient boosting as mean.  
  **Note** - *When the loss function is something other than Mean Squared Error then the value of $f_0$ will be different and not mean* 

### **Step 2:**
  - We take M in our case as the number of decision trees. So,  
    For m = 1 to M:  
    1. For i = 1, 2, ..., N compute $$r_{im} =  - \frac{\delta L(y_i,f(x_i))}{\delta f(x_i)}$$
    Here $r$ is nothing but residual and $r_{im}$ is nothing but residual for row number i in our data with respect to tree m.  
    When we solve this for MSE loss we substitute $$L(y_i,f(x_i)) = \frac{1}{2}\sum_{i=1}^{n} (y_i - \hat{y_i})$$ since $f(x_i)$ is nothing but $\hat{y_i}$, and we remove the summation cause we are going to calculate residual for each row individually anyways.  
    Now when we differentiate this after substitution we get the final answer as $$r_{im} = y_i - f_{m-1}(x_i)$$
    So for example for tree number 1 i.e. $f_1$ and row 1 we will have $$r_{11} = y_1 - f_0(x_1)\text{, and so on for all i}$$  

    2. 
        Then we fit the decision trees to the input X and Y = residuals. After we fit the decision   trees each decision tree gives us *J* number of *terminal regions.*
        #### Terminal Regions :  
          When decision trees are created and fitted on some sprecific data they divide the data into regions. Based on the condition in each node of the decision tree the data gets split into different regions and these regions are called terminal regions.   
          For example - If some data has data points with values greater than 100 and less than 100, and if the decision tree splits the data based on this criteria then this will creaate 2 terminal regions in the data for <100 and >100. If the decision tree further divides the data based on more criterion then the number of terminal regions will increase accordingly.  
          Additionally, the output of a leaf node of a decision tree will be the mean of all the data points in the terminal region to which the leaf node belongs to.

    3. Now we will calulate $\gamma$ for each terminal region. The output value of the decision tree is not the output of gradient boosting. The output of gradient boosting is $\gamma$. So,  
    For each $j$ = 1,2,...,$J_m$ where j is the terminal region, compute $$ \gamma_{jm} = \arg\min_{\lambda} \sum_{x_i \in R_{jm}} L(y_i,f_{m-1}(x_i)+\gamma)$$ 
    So for the first decision tree $m=1$ and for terminal region number 1 $j=1$ so this becomes $$ \gamma_{11} = \arg\min_{\lambda} \sum_{x_i \in R_{11}} L(y_i,f_{0}(x_i)+\gamma)$$
    So consider a dataset with 3 rows and if we make a decision tree with max depth 1 for this dataset it will generate 2 terminal regions. In terminal region $R_1$ we have 1 datapoint and in terminal region $R_2$ we have 2 datapoints. So evaluate the value of $\gamma_{11}$ with this dataset in consideration. Since $R_1$ only has one datapoint we remove the summation sign as $x_i$, which is all the datapoint in a region $R$ is equal to 1. The formula now becomes- $$ \gamma_{11} = \arg\min_{\lambda} \frac{1}{2} L(y_i,f_{0}(x_i)+\gamma)^2$$  
    Now we differentiate with respect to $\gamma$ to get the least possible value of $\gamma$ i.e. argmin. The formula then evaluates to $$\gamma = y_i - f_0(x) - \gamma$$  
    When we solve this and get the value of $\gamma$ for both terminal regions, it turns out that the final answer is similar to the output of the decision tree. Hence, we conclude that when the loss function is MSE (Mean Squared Error) the value of $\gamma$ is nothing but the output of the decision trees. **Note - Only when the loss function is MSE.**
    
    4. Update $f_m = f_{m-1}(x) + \text{Output of decision tree 1}$. So for m=1,  $$f_1 = f_{0}(x) + \text{Output of decision tree}$$  
        For m=2, $$f_2 = f_{1}(x) + \text{Output of decision tree 2} = f_0(x) + \text{Output of decision tree 1} + \text{Output of decision tree 2}$$ and so on
### **Step 3:**
  Output $f_m(x)$