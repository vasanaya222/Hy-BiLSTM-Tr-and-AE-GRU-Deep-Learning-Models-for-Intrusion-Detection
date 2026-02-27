
# Artificial Bee Colony optimization algorithm (CBABCOA)

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

def ba_abc_feature_selection(X_train, y_train):
    
    # Algorithm parameters
    params = {
        'a': 4.0,    
        'r1': 0.5,   
        'r2': 0.5,    
        'beta': 0.5,  
        'phi': 0.1    
    }
    
    # Hyperparameters
    n = 5          
    f_min = 0      
    f_max = 2      
    max_iter = 100
    
    n_features = X_train.shape[1]  
    
    # Define objective function
    def objective_function(solution):
        binary_solution = (1 / (1 + np.exp(-solution)) > 0.5).astype(int)
        if np.sum(binary_solution) == 0:
            return float('inf')
            
        selected_features = np.where(binary_solution == 1)[0]
        
        clf = DecisionTreeClassifier(random_state=42)
        try:
            scores = cross_val_score(clf, 
                                   X_train[:, selected_features], 
                                   y_train, 
                                   cv=3, 
                                   scoring='accuracy')
            mean_accuracy = np.mean(scores)
        except:
            return float('inf')
        
        fitness = (1 - mean_accuracy) + 0.01 * (len(selected_features)/n_features)
        
        return fitness
    
    # Initialize algorithm parameters
    dim = n_features  
    b = np.random.rand(dim)
    l_max = 5
    V_l = 0.1
    A_l = np.full(n, 0.5)  
    r_l = np.full(n, 0.5)  
    X_lj = np.random.rand(dim)
    
    # Initialize population using chaotic mapping
    X = np.zeros((n, dim))
    for i in range(n):
        X[i] = np.mod(b + X_lj - (params['beta']/(2*np.pi)) * np.sin(2*np.pi*X_lj), 1)
    
    # Initialize velocities
    V = np.random.uniform(-1, 1, (n, dim)) * V_l
    
    # Evaluate initial population
    fitness = np.array([objective_function(x) for x in X])
    best_idx = np.argmin(fitness)
    X_best = X[best_idx].copy()
    f_best = fitness[best_idx]
    
    convergence = [f_best]
    
    # Main optimization loop
    for t in range(max_iter):
        freq = f_min + (f_max - f_min) * np.random.rand(n)
        
        for i in range(n):
            V[i] += (X[i] - X_best) * freq[i]
        
        X_new = X + V
        X_new = np.clip(X_new, -4, 4)
        
        for i in range(n):
            if np.random.rand() > r_l[i]:
                for _ in range(l_max):
                    X_temp = params['a'] * X_best * (X_best - 1)
                    X_temp = np.clip(X_temp, -4, 4)
                    f_temp = objective_function(X_temp)
                    if f_temp < f_best:
                        X_best = X_temp.copy()
                        f_best = f_temp
                        A_l[i] *= 0.9
                        r_l[i] *= 1.1
        
        fitness_new = np.array([objective_function(x) for x in X_new])
        
        for i in range(n):
            if (np.random.rand() < A_l[i]) and (fitness_new[i] <= fitness[i]):
                X[i] = X_new[i].copy()
                fitness[i] = fitness_new[i]
                if fitness[i] < f_best:
                    X_best = X[i].copy()
                    f_best = fitness[i]
                    A_l[i] *= 0.9
                    r_l[i] *= 1.1
        
        for i in range(n):
            if np.random.rand() < params['r2']:
                k = np.random.randint(n)
                while k == i:
                    k = np.random.randint(n)
                j = np.random.randint(dim)
                X[i, j] = X[i, j] + params['phi'] * (X[i, j] - X[k, j])
                X[i] = np.clip(X[i], -4, 4)
                fitness[i] = objective_function(X[i])
                if fitness[i] < f_best:
                    X_best = X[i].copy()
                    f_best = fitness[i]
        
        convergence.append(f_best)
        
        if t % 1 == 0:
            binary_sol = (1 / (1 + np.exp(-X_best)) > 0.5).astype(int)
            # print(f"Iter {t}: Fitness {f_best:.4f}, Features {np.sum(binary_sol)}")
    
    binary_solution = (1 / (1 + np.exp(-X_best)) > 0.5).astype(int)
    best_feature_indices = np.where(binary_solution == 1)[0]
    
    return best_feature_indices, f_best, convergence

def feature_selection(Data, selected_features):

    selected_features = np.array(selected_features)
    
    # Select the columns by index position using iloc
    Data_selected = Data.iloc[:, selected_features]
    return Data_selected

def feature_selection1(Data, selected_features):

    selected_features = np.array(selected_features)
    
    # Select the columns by index position using iloc
    Data_selected = Data[:, selected_features]
    return Data_selected
