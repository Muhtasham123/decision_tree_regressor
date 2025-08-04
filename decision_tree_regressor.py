import numpy as np

# Columns: [Area in sqft, Number of Bedrooms, Distance to City Center (km), Age of House]
X = np.array([
    [850, 2, 5.0, 10],
    [900, 2, 4.0, 5],
    [1200, 3, 7.0, 15],
    [1500, 3, 6.5, 20],
    [2000, 4, 10.0, 5],
    [1800, 4, 8.0, 8],
    [3000, 5, 15.0, 2],
    [400, 1, 2.0, 25],
    [600, 1, 1.5, 30],
    [1000, 2, 3.0, 7],
])

# Rent prices in dollars (target variable)
y = np.array([
    1200,
    1300,
    1700,
    1900,
    2500,
    2300,
    3500,
    700,
    900,
    1400
])

def MSE(y):
    if(len(y) < 1):
        return None 
    
    prediction = np.mean(y)
    mse = np.mean((y - prediction) ** 2)
    return mse

def feature_thr_selection(X,y):
    best_feature = None
    best_thr = None
    lowest_mse = float('inf')
    for feature in range(X.shape[1]):
        for thr in np.unique(X[:,feature]):
            left_y = y[X[:,feature] < thr]
            right_y = y[X[:,feature] >= thr]

            left_mse = MSE(left_y)
            right_mse = MSE(right_y)

            if(left_mse is None or right_mse is None):
                continue

            total_mse = (len(left_y) / len(y) * left_mse) + (len(right_y) / len(y) * right_mse)

            if(total_mse <= lowest_mse):
                lowest_mse = total_mse
                best_feature = feature
                best_thr = thr

    return best_feature,best_thr

class Node:
    def __init__(self,left=None,right=None,value=None,feature=None,threshold=None):
        self.left = left
        self.right = right
        self.feature = feature
        self.threshold = threshold
        self.value = value

class Decision_tree:
    def __init__(self,max_depth=5):
        self.root = None
        self.max_depth = max_depth

    def is_leaf(self,node):
        return node.left == None and node.right == None
    
    def build_tree(self,X,y,new_depth=0):

        if(new_depth > self.max_depth):
            return Node(value=np.mean(y))
        
        feature,threshold = feature_thr_selection(X,y)
        if(feature == None):
            return Node(value=np.mean(y))
        
        left_mask = X[:,feature] < threshold
        right_mask = X[:,feature] >= threshold

        new_depth += 1 
        left = self.build_tree(X[left_mask],y[left_mask],new_depth)
        right = self.build_tree(X[right_mask],y[right_mask],new_depth)

        return Node(left=left,right=right,feature=feature,threshold=threshold)
    
    def fit(self,X,y):
        self.root = self.build_tree(X,y,new_depth=0)

    def predict(self,X,node):
        if(self.is_leaf(node)):
            return node.value
        
        if(X[node.feature] < node.threshold):
            return self.predict(X,node.left)

        return self.predict(X,node.right)


tree = Decision_tree(max_depth=5)
tree.fit(X,y)
print(tree.predict([1000, 2, 3.0, 7],tree.root)) 