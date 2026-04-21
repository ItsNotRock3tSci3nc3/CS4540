# In Depth: k-Means Clustering

In the previous chapters we explored unsupervised machine learning models for dimensionality reduction.
Now we will move on to another class of unsupervised machine learning models: clustering algorithms.
Clustering algorithms seek to learn, from the properties of the data, an optimal division or discrete labeling of groups of points.

Many clustering algorithms are available in Scikit-Learn and elsewhere, but perhaps the simplest to understand is an algorithm known as *k-means clustering*, which is implemented in `sklearn.cluster.KMeans`.

We begin with the standard imports:


```python
%matplotlib inline
import matplotlib.pyplot as plt
plt.style.use('seaborn-whitegrid')
import numpy as np
```

## Introducing k-Means

The *k*-means algorithm searches for a predetermined number of clusters within an unlabeled multidimensional dataset.
It accomplishes this using a simple conception of what the optimal clustering looks like:

- The *cluster center* is the arithmetic mean of all the points belonging to the cluster.
- Each point is closer to its own cluster center than to other cluster centers.

Those two assumptions are the basis of the *k*-means model.
We will soon dive into exactly *how* the algorithm reaches this solution, but for now let's take a look at a simple dataset and see the *k*-means result.

First, let's generate a two-dimensional dataset containing four distinct blobs.
To emphasize that this is an unsupervised algorithm, we will leave the labels out of the visualization (see the following figure):


```python
from sklearn.datasets import make_blobs
X, y_true = make_blobs(n_samples=300, centers=4,
                       cluster_std=0.60, random_state=0)
plt.scatter(X[:, 0], X[:, 1], s=50);
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_5_0.png)
    


By eye, it is relatively easy to pick out the four clusters.
The *k*-means algorithm does this automatically, and in Scikit-Learn uses the typical estimator API:


```python
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=4)
kmeans.fit(X)
y_kmeans = kmeans.predict(X)
```

Let's visualize the results by plotting the data colored by these labels (the following figure).
We will also plot the cluster centers as determined by the *k*-means estimator:


```python
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='black', s=200);
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_9_0.png)
    


The good news is that the *k*-means algorithm (at least in this simple case) assigns the points to clusters very similarly to how we might assign them by eye.
But you might wonder how this algorithm finds these clusters so quickly: after all, the number of possible combinations of cluster assignments is exponential in the number of data points—an exhaustive search would be very, very costly.
Fortunately for us, such an exhaustive search is not necessary: instead, the typical approach to *k*-means involves an intuitive iterative approach known as *expectation–maximization*.

## Expectation–Maximization

Expectation–maximization (E–M) is a powerful algorithm that comes up in a variety of contexts within data science.
*k*-means is a particularly simple and easy-to-understand application of the algorithm, and we will walk through it briefly here.
In short, the expectation–maximization approach here consists of the following procedure:

1. Guess some cluster centers.
2. Repeat until converged:
   1. *E-step*: Assign points to the nearest cluster center.
   2. *M-step*: Set the cluster centers to the mean of their assigned points.

Here the *E-step* or *expectation step* is so named because it involves updating our expectation of which cluster each point belongs to.
The *M-step* or *maximization step* is so named because it involves maximizing some fitness function that defines the locations of the cluster centers—in this case, that maximization is accomplished by taking a simple mean of the data in each cluster.

The literature about this algorithm is vast, but can be summarized as follows: under typical circumstances, each repetition of the E-step and M-step will always result in a better estimate of the cluster characteristics.

We can visualize the algorithm as shown in the following figure.
For the particular initialization shown here, the clusters converge in just three iterations.
(For an interactive version of this figure, refer to the code in the online [appendix](https://github.com/jakevdp/PythonDataScienceHandbook/blob/master/notebooks/06.00-Figure-Code.ipynb#Interactive-K-Means).)

![(run code in Appendix to generate image)](https://github.com/jakevdp/PythonDataScienceHandbook/blob/master/notebooks/images/05.11-expectation-maximization.png?raw=1)
[figure source in Appendix](https://github.com/jakevdp/PythonDataScienceHandbook/blob/master/notebooks/06.00-Figure-Code.ipynb#Expectation-Maximization)

The *k*-means algorithm is simple enough that we can write it in a few lines of code.
The following is a very basic implementation (see the following figure):


```python
from sklearn.metrics import pairwise_distances_argmin

def find_clusters(X, n_clusters, rseed=2):
    # 1. Randomly choose clusters
    rng = np.random.RandomState(rseed)
    i = rng.permutation(X.shape[0])[:n_clusters]
    centers = X[i]

    while True:
        # 2a. Assign labels based on closest center
        labels = pairwise_distances_argmin(X, centers)

        # 2b. Find new centers from means of points
        new_centers = np.array([X[labels == i].mean(0)
                                for i in range(n_clusters)])

        # 2c. Check for convergence
        if np.all(centers == new_centers):
            break
        centers = new_centers

    return centers, labels

centers, labels = find_clusters(X, 4)
plt.scatter(X[:, 0], X[:, 1], c=labels,
            s=50, cmap='viridis');
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_15_0.png)
    


Most well-tested implementations will do a bit more than this under the hood, but the preceding function gives the gist of the expectation–maximization approach.

There are a few caveats to be aware of when using the expectation–maximization algorithm:

#### The globally optimal result may not be achieved
First, although the E–M procedure is guaranteed to improve the result in each step, there is no assurance that it will lead to the *global* best solution.
For example, if we use a different random seed in our simple procedure, the particular starting guesses lead to poor results (see the following figure):


```python
centers, labels = find_clusters(X, 4, rseed=0)
plt.scatter(X[:, 0], X[:, 1], c=labels,
            s=50, cmap='viridis');
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_19_0.png)
    


Here the E–M approach has converged, but has not converged to a globally optimal configuration. For this reason, it is common for the algorithm to be run for multiple starting guesses, as indeed Scikit-Learn does by default (the number is set by the ``n_init`` parameter, which defaults to 10).

#### The number of clusters must be selected beforehand
Another common challenge with *k*-means is that you must tell it how many clusters you expect: it cannot learn the number of clusters from the data.
For example, if we ask the algorithm to identify six clusters, it will happily proceed and find the best six clusters, as shown in Figure 47-6:


```python
labels = KMeans(6, random_state=0).fit_predict(X)
plt.scatter(X[:, 0], X[:, 1], c=labels,
            s=50, cmap='viridis');
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_22_0.png)
    


Whether the result is meaningful is a question that is difficult to answer definitively; one approach that is rather intuitive, but that we won't discuss further here, is called [silhouette analysis](http://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html).

Alternatively, you might use a more complicated clustering algorithm that has a better quantitative measure of the fitness per number of clusters (e.g., Gaussian mixture models; see [In Depth: Gaussian Mixture Models](05.12-Gaussian-Mixtures.ipynb)) or which *can* choose a suitable number of clusters (e.g., DBSCAN, mean-shift, or affinity propagation, all available in the `sklearn.cluster` submodule).

#### k-means is limited to linear cluster boundaries
The fundamental model assumptions of *k*-means (points will be closer to their own cluster center than to others) means that the algorithm will often be ineffective if the clusters have complicated geometries.

In particular, the boundaries between *k*-means clusters will always be linear, which means that it will fail for more complicated boundaries.
Consider the following data, along with the cluster labels found by the typical *k*-means approach (see the following figure):


```python
from sklearn.datasets import make_moons
X, y = make_moons(200, noise=.05, random_state=0)
```


```python
labels = KMeans(2, random_state=0).fit_predict(X)
plt.scatter(X[:, 0], X[:, 1], c=labels,
            s=50, cmap='viridis');
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_26_0.png)
    


This situation is reminiscent of the discussion in [In-Depth: Support Vector Machines](05.07-Support-Vector-Machines.ipynb), where we used a kernel transformation to project the data into a higher dimension where a linear separation is possible.
We might imagine using the same trick to allow *k*-means to discover non-linear boundaries.

One version of this kernelized *k*-means is implemented in Scikit-Learn within the ``SpectralClustering`` estimator.
It uses the graph of nearest neighbors to compute a higher-dimensional representation of the data, and then assigns labels using a *k*-means algorithm (see the following figure):


```python
from sklearn.cluster import SpectralClustering
model = SpectralClustering(n_clusters=2, affinity='nearest_neighbors',
                           assign_labels='kmeans')
labels = model.fit_predict(X)
plt.scatter(X[:, 0], X[:, 1], c=labels,
            s=50, cmap='viridis');
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_28_0.png)
    


We see that with this kernel transform approach, the kernelized *k*-means is able to find the more complicated nonlinear boundaries between clusters.

#### k-means can be slow for large numbers of samples
Because each iteration of *k*-means must access every point in the dataset, the algorithm can be relatively slow as the number of samples grows.
You might wonder if this requirement to use all data at each iteration can be relaxed; for example, you might just use a subset of the data to update the cluster centers at each step.
This is the idea behind batch-based *k*-means algorithms, one form of which is implemented in `sklearn.cluster.MiniBatchKMeans`.
The interface for this is the same as for standard `KMeans`; we will see an example of its use as we continue our discussion.

## Examples

Being careful about these limitations of the algorithm, we can use *k*-means to our advantage in a variety of situations.
We'll now take a look at a couple of examples.

### Example 1: k-Means on Digits

To start, let's take a look at applying *k*-means on the same simple digits data that we saw in [In-Depth: Decision Trees and Random Forests](05.08-Random-Forests.ipynb) and [In Depth: Principal Component Analysis](05.09-Principal-Component-Analysis.ipynb).
Here we will attempt to use *k*-means to try to identify similar digits *without using the original label information*; this might be similar to a first step in extracting meaning from a new dataset about which you don't have any *a priori* label information.

We will start by loading the dataset, then find the clusters.
Recall that the digits dataset consists of 1,797 samples with 64 features, where each of the 64 features is the brightness of one pixel in an 8 × 8 image:


```python
from sklearn.datasets import load_digits
digits = load_digits()
digits.data.shape
```




    (1797, 64)



The clustering can be performed as we did before:


```python
kmeans = KMeans(n_clusters=10, random_state=0)
clusters = kmeans.fit_predict(digits.data)
kmeans.cluster_centers_.shape
```




    (10, 64)



The result is 10 clusters in 64 dimensions.
Notice that the cluster centers themselves are 64-dimensional points, and can be interpreted as representing the "typical" digit within the cluster.
Let's see what these cluster centers look like (see the following figure):


```python
fig, ax = plt.subplots(2, 5, figsize=(8, 3))
centers = kmeans.cluster_centers_.reshape(10, 8, 8)
for axi, center in zip(ax.flat, centers):
    axi.set(xticks=[], yticks=[])
    axi.imshow(center, interpolation='nearest', cmap=plt.cm.binary)
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_37_0.png)
    


We see that *even without the labels*, ``KMeans`` is able to find clusters whose centers are recognizable digits, with perhaps the exception of 1 and 8.

Because *k*-means knows nothing about the identities of the clusters, the 0–9 labels may be permuted.
We can fix this by matching each learned cluster label with the true labels found in the clusters:


```python
from scipy.stats import mode

labels = np.zeros_like(clusters)
for i in range(10):
    mask = (clusters == i)
    labels[mask] = mode(digits.target[mask])[0]
```

Now we can check how accurate our unsupervised clustering was in finding similar digits within the data:


```python
from sklearn.metrics import accuracy_score
accuracy_score(digits.target, labels)
```




    0.7935447968836951



With just a simple *k*-means algorithm, we discovered the correct grouping for 80% of the input digits!
Let's check the confusion matrix for this, visualized in the following figure:


```python
from sklearn.metrics import confusion_matrix
import seaborn as sns
mat = confusion_matrix(digits.target, labels)
sns.heatmap(mat.T, square=True, annot=True, fmt='d',
            cbar=False, cmap='Blues',
            xticklabels=digits.target_names,
            yticklabels=digits.target_names)
plt.xlabel('true label')
plt.ylabel('predicted label');
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_43_0.png)
    


As we might expect from the cluster centers we visualized before, the main point of confusion is between the eights and ones.
But this still shows that using *k*-means, we can essentially build a digit classifier *without reference to any known labels*!

Just for fun, let's try to push this even farther.
We can use the t-distributed stochastic neighbor embedding algorithm (mentioned in [In-Depth: Manifold Learning](05.10-Manifold-Learning.ipynb)) to preprocess the data before performing *k*-means.
t-SNE is a nonlinear embedding algorithm that is particularly adept at preserving points within clusters.
Let's see how it does:


```python
from sklearn.manifold import TSNE

# Project the data: this step will take several seconds
tsne = TSNE(n_components=2, init='random',
            learning_rate='auto',random_state=0)
digits_proj = tsne.fit_transform(digits.data)

# Compute the clusters
kmeans = KMeans(n_clusters=10, random_state=0)
clusters = kmeans.fit_predict(digits_proj)

# Permute the labels
labels = np.zeros_like(clusters)
for i in range(10):
    mask = (clusters == i)
    labels[mask] = mode(digits.target[mask])[0]

# Compute the accuracy
accuracy_score(digits.target, labels)
```




    0.9415692821368948



That's a 94% classification accuracy *without using the labels*.
This is the power of unsupervised learning when used carefully: it can extract information from the dataset that it might be difficult to extract by hand or by eye.

### Example 2: k-Means for Color Compression

One interesting application of clustering is in color compression within images (this example is adapted from Scikit-Learn's ["Color Quantization Using K-Means"](https://scikit-learn.org/stable/auto_examples/cluster/plot_color_quantization.html).
For example, imagine you have an image with millions of colors.
In most images, a large number of the colors will be unused, and many of the pixels in the image will have similar or even identical colors.

For example, consider the image shown in the following figure, which is from the Scikit-Learn `datasets` module (for this to work, you'll have to have the `PIL` Python package installed):
(For a color version of this and following images, see the online version of this book).


```python
# Note: this requires the PIL package to be installed
from sklearn.datasets import load_sample_image
china = load_sample_image("china.jpg")
ax = plt.axes(xticks=[], yticks=[])
ax.imshow(china);
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_48_0.png)
    


The image itself is stored in a three-dimensional array of size `(height, width, RGB)`, containing red/blue/green contributions as integers from 0 to 255:


```python
china.shape
```




    (427, 640, 3)



One way we can view this set of pixels is as a cloud of points in a three-dimensional color space.
We will reshape the data to `[n_samples, n_features]` and rescale the colors so that they lie between 0 and 1:


```python
data = china / 255.0  # use 0...1 scale
data = data.reshape(-1, 3)
data.shape
```




    (273280, 3)



We can visualize these pixels in this color space, using a subset of 10,000 pixels for efficiency (see the following figure):


```python
def plot_pixels(data, title, colors=None, N=10000):
    if colors is None:
        colors = data

    # choose a random subset
    rng = np.random.default_rng(0)
    i = rng.permutation(data.shape[0])[:N]
    colors = colors[i]
    R, G, B = data[i].T

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    ax[0].scatter(R, G, color=colors, marker='.')
    ax[0].set(xlabel='Red', ylabel='Green', xlim=(0, 1), ylim=(0, 1))

    ax[1].scatter(R, B, color=colors, marker='.')
    ax[1].set(xlabel='Red', ylabel='Blue', xlim=(0, 1), ylim=(0, 1))

    fig.suptitle(title, size=20);
```


```python
plot_pixels(data, title='Input color space: 16 million possible colors')
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_55_0.png)
    


Now let's reduce these 16 million colors to just 16 colors, using a *k*-means clustering across the pixel space.
Because we are dealing with a very large dataset, we will use the mini-batch *k*-means, which operates on subsets of the data to compute the result (shown in the following figure) much more quickly than the standard *k*-means algorithm:


```python
from sklearn.cluster import MiniBatchKMeans
kmeans = MiniBatchKMeans(16)
kmeans.fit(data)
new_colors = kmeans.cluster_centers_[kmeans.predict(data)]

plot_pixels(data, colors=new_colors,
            title="Reduced color space: 16 colors")
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_57_0.png)
    


The result is a recoloring of the original pixels, where each pixel is assigned the color of its closest cluster center.
Plotting these new colors in the image space rather than the pixel space shows us the effect of this (see the following figure):


```python
china_recolored = new_colors.reshape(china.shape)

fig, ax = plt.subplots(1, 2, figsize=(16, 6),
                       subplot_kw=dict(xticks=[], yticks=[]))
fig.subplots_adjust(wspace=0.05)
ax[0].imshow(china)
ax[0].set_title('Original Image', size=16)
ax[1].imshow(china_recolored)
ax[1].set_title('16-color Image', size=16);
```


    
![png](05_11_K_Means_pytorch_files/05_11_K_Means_pytorch_59_0.png)
    


Some detail is certainly lost in the rightmost panel, but the overall image is still easily recognizable.
In terms of the bytes required to store the raw data, the image on the right achieves a compression factor of around 1 million!
Now, this kind of approach is not going to match the fidelity of purpose-built image compression schemes like JPEG, but the example shows the power of thinking outside of the box with unsupervised methods like *k*-means.

## PyTorch Implementation of K-Means

In this section we re-implement K-Means clustering using **PyTorch** tensors. The assignment step uses broadcasting to compute all pairwise squared-Euclidean distances in one vectorised operation, making it straightforward to move to a GPU.


```python
import torch
import numpy as np
import matplotlib.pyplot as plt

print(f'PyTorch version : {torch.__version__}')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device    : {device}')
```

### TorchKMeans class


```python
class TorchKMeans:
    """
    K-Means (Lloyd's algorithm) implemented with PyTorch.
    API mirrors sklearn.cluster.KMeans.
    Pass device='cuda' to run on GPU.
    """
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-4,
                 n_init=10, random_state=None, device='cpu'):
        self.n_clusters  = n_clusters
        self.max_iter    = max_iter
        self.tol         = tol
        self.n_init      = n_init
        self.random_state = random_state
        self.device      = torch.device(device)
        self.cluster_centers_ = None
        self.labels_          = None
        self.inertia_         = None
        self.n_iter_          = None

    def _assign(self, X, centroids):
        """Assign each point to its nearest centroid (squared L2)."""
        # (n,1,d) - (1,k,d) -> (n,k)
        diffs = X.unsqueeze(1) - centroids.unsqueeze(0)
        return (diffs ** 2).sum(dim=2).argmin(dim=1)

    def _update(self, X, labels):
        """Recompute centroids as cluster means."""
        new_c = torch.zeros(self.n_clusters, X.shape[1], device=self.device)
        for k in range(self.n_clusters):
            mask = (labels == k)
            new_c[k] = X[mask].mean(dim=0) if mask.any() else float('nan')
        return new_c

    def _inertia(self, X, labels, centroids):
        total = torch.tensor(0.0, device=self.device)
        for k in range(self.n_clusters):
            mask = (labels == k)
            if mask.any():
                total += ((X[mask] - centroids[k]) ** 2).sum()
        return total.item()

    def _run_once(self, X, seed):
        np_rng = np.random.default_rng(seed)
        idx = np_rng.choice(X.shape[0], self.n_clusters, replace=False)
        centroids = X[idx].clone()
        for it in range(self.max_iter):
            labels   = self._assign(X, centroids)
            new_c    = self._update(X, labels)
            nan_mask = torch.isnan(new_c[:, 0])
            new_c[nan_mask] = centroids[nan_mask]   # keep empty clusters
            shift    = (new_c - centroids).norm(dim=1).max().item()
            centroids = new_c
            if shift < self.tol:
                break
        labels = self._assign(X, centroids)
        return centroids, labels, self._inertia(X, labels, centroids), it + 1

    def fit(self, X):
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32, device=self.device)
        best = float('inf')
        base = self.random_state or 0
        for i in range(self.n_init):
            c, l, inertia, n_it = self._run_once(X, base + i)
            if inertia < best:
                best, self.cluster_centers_, self.labels_ = inertia, c, l
                self.inertia_, self.n_iter_ = inertia, n_it
        return self

    def predict(self, X):
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32, device=self.device)
        return self._assign(X, self.cluster_centers_).cpu().numpy()

    def fit_predict(self, X):
        return self.fit(X).labels_.cpu().numpy()
```

### Clustering blobs — sklearn vs PyTorch comparison


```python
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans as SklearnKMeans

X_blobs, y_true = make_blobs(n_samples=300, centers=4,
                              cluster_std=0.60, random_state=0)

sk_km = SklearnKMeans(n_clusters=4, n_init=10, random_state=0).fit(X_blobs)
my_km = TorchKMeans(  n_clusters=4, n_init=10, random_state=0).fit(X_blobs)

print(f'sklearn  inertia: {sk_km.inertia_:.2f}  iters: {sk_km.n_iter_}')
print(f'PyTorch  inertia: {my_km.inertia_:.2f}  iters: {my_km.n_iter_}')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, labs, cents, title in zip(
        axes,
        [sk_km.labels_,               my_km.labels_.cpu().numpy()],
        [sk_km.cluster_centers_,      my_km.cluster_centers_.cpu().numpy()],
        ['sklearn KMeans',            'PyTorch TorchKMeans']):
    ax.scatter(X_blobs[:, 0], X_blobs[:, 1], c=labs, cmap='viridis', s=20, alpha=0.7)
    ax.scatter(cents[:, 0], cents[:, 1], c='red', marker='X', s=200, zorder=5, label='Centroids')
    ax.set_title(title); ax.legend();
```

### Elbow method (PyTorch)


```python
inertias = []
k_range  = range(1, 11)
for k in k_range:
    km = TorchKMeans(n_clusters=k, n_init=10, random_state=0).fit(X_blobs)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(k_range, inertias, 'o-', color='steelblue', linewidth=2)
plt.axvline(4, linestyle=':', color='grey', label='True k=4')
plt.xlabel('Number of clusters k')
plt.ylabel('Inertia (WCSS)')
plt.title('Elbow Method — PyTorch K-Means')
plt.legend(); plt.grid(alpha=0.3);
```

### Color compression with PyTorch K-Means


```python
from sklearn.datasets import load_sample_image
import warnings; warnings.filterwarnings('ignore')

china = load_sample_image('china.jpg')
h, w, c = china.shape
X_pix = china.reshape(-1, 3).astype(np.float32) / 255.0

# Subsample for speed (full image on GPU: remove the slice)
rng = np.random.default_rng(0)
idx = rng.choice(len(X_pix), size=10_000, replace=False)
km_color = TorchKMeans(n_clusters=16, n_init=3, random_state=0)
km_color.fit(X_pix[idx])

all_labels = km_color.predict(X_pix)
centers_np = km_color.cluster_centers_.cpu().numpy()
recolored  = (centers_np[all_labels] * 255).clip(0, 255).astype(np.uint8)
china_recolored_torch = recolored.reshape(h, w, c)

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].imshow(china);                   ax[0].set_title('Original'); ax[0].axis('off')
ax[1].imshow(china_recolored_torch);   ax[1].set_title('PyTorch K-Means (16 colors)'); ax[1].axis('off')
plt.suptitle('Color Compression — PyTorch K-Means', fontsize=13);
```
