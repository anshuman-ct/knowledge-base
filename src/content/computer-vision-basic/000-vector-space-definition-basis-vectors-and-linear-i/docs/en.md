## 1. Motivation

Vector space theory forms the unifying mathematical architecture underlying modern computational intelligence, numerical analysis, signal processing, and computer vision systems. The fundamental motivation behind abstract vector spaces is to establish a rigorous, coordinate-invariant framework in which geometric and analytical concepts—such as directional arrows, continuous functions, discrete image arrays, and high-dimensional deep learning feature maps—can be manipulated using a shared set of algebraic operations.

Historically, classical geometry operated within static, low-dimensional Euclidean spaces ($R^2$ and $R^3$) relying on synthetic geometric proofs and explicit spatial coordinates. As physical sciences and applied mathematics evolved through the eighteenth and nineteenth centuries, the necessity of solving large systems of linear differential equations and modeling multi-variable physical systems demanded a coordinate-free framework. Hermann Grassmann introduced the core algebraic foundations of linear combinations, linear independence, and dimensionality in his seminal 1844 and 1862 work, *Ausdehnungslehre (Theory of Extension)*. Giuseppe Peano later formalized the complete axiomatic definition of a vector space over an abstract field in 1888, decoupling the linear algebraic properties of vectors from their geometric or numeric implementations.

In early computational paradigms, image processing and pattern recognition treated images as rigid grids of numerical values. Classical algorithms operated via direct element-wise manipulations, manual spatial filtering, or heuristic matrix transformations. These early approaches suffered from severe limitations:

- **Coordinate Sensitivity**: Algorithms tied strictly to pixel coordinates failed to generalize under spatial transformations, scale shifts, and rigid or non-rigid deformations.
- **Dimensional Redundancy**: High-dimensional pixel arrays contain immense spatial redundancy. Treating every pixel as an independent degree of freedom leads to memory blowups and severe computational inefficiency.
- **Numerical Instability**: Inverting linear systems or projecting data without explicit linear independence guarantees leads to catastrophic rounding errors and ill-conditioned systems.

The evolutionary trajectory toward modern vector space theory resolved these limitations by establishing coordinate-invariant operations, minimal non-redundant generator sets, and stable subspace projections. In modern deep learning and computer vision architectures, vector space theory governs how convolutional feature maps are structured, how Transformer self-attention layers project token embeddings across query-key-value subspaces, and how continuous implicit neural representations (such as Neural Radiance Fields) construct high-frequency spatial mapping functions.

## 2. Prerequisites

A rigorous understanding of vector space theory requires an intuitive and formal grounding in several underlying mathematical structures.

### Sets, Binary Operations, and Algebraic Structures
A set $S$ is a well-defined collection of distinct objects. A binary operation $\circ$ on $S$ is a rule that assigns to every ordered pair of elements $(a,b) \in S \times S$ a unique element $a \circ b \in S$.

An algebraic group $(G,\circ)$ is a set $G$ combined with a binary operation $\circ$ that satisfies closure ($a \circ b \in G$), associativity ($(a \circ b) \circ c = a \circ (b \circ c)$), the existence of a unique identity element $e \in G$ such that $a \circ e = a$, and the existence of an inverse element $a^{-1} \in G$ for every element such that $a \circ a^{-1} = e$. If the operation is also commutative ($a \circ b = b \circ a$), the group is called an abelian (or commutative) group.

### Algebraic Fields
A field $F$ is a fundamental algebraic structure consisting of a set equipped with two binary operations, addition ($+$) and multiplication ($\cdot$), satisfying the following conditions for all $a, b, c \in F$:

- **Additive and Multiplicative Group Properties**: $(F,+)$ is an abelian group with additive identity $0$. $(F\setminus\{0\},\cdot)$ is an abelian group with multiplicative identity $1$.
- **Distributivity**: Multiplication distributes over addition, such that $a \cdot (b+c) = a \cdot b + a \cdot c$ and $(a+b) \cdot c = a \cdot c + b \cdot c$.

In machine learning and computer vision, the operational scalar field $F$ is almost universally the field of real numbers $\mathbb{R}$ or complex numbers $\mathbb{C}$.

### Cartesian Products and Tuple Spaces
Given a field $F$ and a positive integer $n$, the $n$-fold Cartesian product $F^n$ represents the set of all ordered $n$-tuples:

$$F^n = \{(x_1, x_2, \dots, x_n) \mid x_i \in F\}$$

An RGB image with spatial resolution $H \times W$ and three color channels is fundamentally an element of the continuous tuple space $\mathbb{R}^{H \times W \times 3}$.

### Matrix Arithmetic and Linear Transformations
A matrix $A \in F^{m \times n}$ represents an array of scalars organized into $m$ rows and $n$ columns. Matrix multiplication $C = AB$ maps input vectors from domain $F^n$ to codomain $F^m$, where entry $C_{ij}$ is evaluated via the inner product of row $i$ of matrix $A$ and column $j$ of matrix $B$:

$$C_{ij} = \sum_{k=1}^p A_{ik} B_{kj}$$

A mapping $T : V \to W$ between two linear spaces over field $F$ is a linear transformation if it preserves vector addition ($T(u+v) = T(u)+T(v)$) and scalar multiplication ($T(\alpha v) = \alpha T(v)$) for all $u, v \in V$ and $\alpha \in F$.

## 3. Fundamental Concepts

### Vector Space Definition

#### Intuition
A vector space is an abstract algebraic playground equipped with precise rules governing vector addition and scalar scaling. The individual objects contained within the space—whether spatial arrows, polynomial functions, image feature tensors, or audio waveforms—are abstracted away. The only requirement is that combining elements via addition or stretching them via scalar multiplication keeps the result inside the space, maintaining absolute structural consistency.

#### Formal Axiomatic Definition
A vector space (or linear space) over a field $F$ is a set $V$ combined with two binary operations:

- **Vector Addition**: $+ : V \times V \to V$, mapping $(u, v) \mapsto u + v$.
- **Scalar Multiplication**: $\cdot : F \times V \to V$, mapping $(\alpha, v) \mapsto \alpha v$.

These operations must satisfy ten axioms for all $u, v, w \in V$ and all $\alpha, \beta \in F$:

| Axiom | Name | Mathematical Statement |
| :--- | :--- | :--- |
| A1 | Closure under Addition | $\forall u,v \in V, u+v \in V$ |
| A2 | Commutativity of Addition | $\forall u,v \in V, u+v = v+u$ |
| A3 | Associativity of Addition | $\forall u,v,w \in V, (u+v)+w = u+(v+w)$ |
| A4 | Additive Identity Element | $\exists 0 \in V \text{ s.t. } \forall v \in V, v+0 = v$ |
| A5 | Additive Inverse Element | $\forall v \in V, \exists (-v) \in V \text{ s.t. } v+(-v) = 0$ |
| S1 | Closure under Scalar Multiplication | $\forall \alpha \in F, \forall v \in V, \alpha v \in V$ |
| S2 | Identity Element of Scalar Multiplication | $\exists 1 \in F \text{ s.t. } \forall v \in V, 1 \cdot v = v$ |
| S3 | Compatibility of Scalar Multiplication | $\forall \alpha,\beta \in F, \forall v \in V, \alpha(\beta v) = (\alpha\beta)v$ |
| S4 | Scalar Distributivity over Vector Addition | $\forall \alpha \in F, \forall u,v \in V, \alpha(u+v) = \alpha u + \alpha v$ |
| S5 | Vector Distributivity over Scalar Addition | $\forall \alpha,\beta \in F, \forall v \in V, (\alpha+\beta)v = \alpha v + \beta v$ |

#### Practical Interpretation
In machine learning, vector space axioms provide the mathematical backing for interpolation and manipulation within latent feature spaces. When a generative adversarial network (GAN) performs latent vector arithmetic (e.g., adding a vector representing "glasses" to an embedding representing "face"), the operation relies on scalar scaling and vector addition remaining fully contained within the valid latent vector space.

#### Visual Intuition
Consider an infinite flat plane intersecting the origin in three-dimensional space. Any vector drawn from the origin whose tip lands on this plane can be scaled (stretched, shrunk, flipped) or added to any other vector on the plane, and the resulting vector's tip will always land on the exact same plane.

#### Common Misconceptions
- **Misconception**: Vectors are exclusively spatial arrows or ordered numerical column arrays.
  **Correction**: Array spaces such as $\mathbb{R}^n$ are specific concrete instances. Continuous polynomial functions $P_n(x)$, square-integrable signal functions $L^2(\mathbb{R})$, and tensor spaces $\mathbb{R}^{C \times H \times W}$ are all valid vector spaces under appropriate operational definitions.
- **Misconception**: The zero vector $0$ is simply the integer zero.
  **Correction**: The zero vector $0$ is the unique additive identity element of $V$. In matrix spaces $\mathbb{R}^{m \times n}$, it is the zero matrix; in function spaces, it is the zero function $f(x)=0$.

### Vector Subspaces

#### Intuition
A subspace is a fully self-contained linear space embedded within a larger parent vector space. It uses the exact same addition and scalar multiplication operations as the parent space, but forms a complete linear space in its own right.

#### Formal Definition
A non-empty subset $W \subseteq V$ of a vector space $V$ over field $F$ is a subspace of $V$ if and only if $W$ satisfies three closure conditions:

1. Contains Zero Vector: $0 \in W$.
2. Additive Closure: $\forall u,v \in W \implies u+v \in W$.
3. Scalar Multiplication Closure: $\forall \alpha \in F, \forall v \in W \implies \alpha v \in W$.

#### Fundamental Subspaces of a Matrix
For any linear transformation matrix $A \in \mathbb{R}^{m \times n}$, linear algebra establishes four canonical fundamental subspaces:

| Subspace | Mathematical Formalization | Ambient Space | Conceptual Meaning |
| :--- | :--- | :--- | :--- |
| Column Space (Image) | $Col(A) = \{y \in \mathbb{R}^m \mid y = Ax, x \in \mathbb{R}^n\}$ | $\mathbb{R}^m$ | The subspace of all possible outputs reachable by transformation $A$. |
| Nullspace (Kernel) | $Null(A) = \{x \in \mathbb{R}^n \mid Ax = 0\}$ | $\mathbb{R}^n$ | The subspace of all input vectors mapped to the zero vector. |
| Row Space | $Row(A) = Col(A^T) = \{x \in \mathbb{R}^n \mid x = A^T y, y \in \mathbb{R}^m\}$ | $\mathbb{R}^n$ | The subspace spanned by the transposed row vectors of matrix $A$. |
| Left Nullspace | $Null(A^T) = \{y \in \mathbb{R}^m \mid A^T y = 0\}$ | $\mathbb{R}^m$ | The subspace of vectors orthogonal to the column space $Col(A)$. |

### Linear Combinations and Span

#### Intuition
A linear combination represents the process of scaling a set of vectors and adding them together. The span of a set of vectors represents the entire region of space reachable using those vectors.

#### Formal Definition
Given a set of vectors $S = \{v_1, v_2, \dots, v_k\} \subset V$, a linear combination is any element $w \in V$ expressible as:

$$w = \sum_{i=1}^k \alpha_i v_i = \alpha_1 v_1 + \alpha_2 v_2 + \dots + \alpha_k v_k \quad (\alpha_i \in F)$$

The span of $S$, denoted $Span(S)$, is the set containing all possible linear combinations formed by the vectors in $S$:

$$Span(S) = \left\{ \sum_{i=1}^k \alpha_i v_i \;\middle|\; k \in \mathbb{N}, v_i \in S, \alpha_i \in F \right\}$$

$Span(S)$ is guaranteed to be a valid subspace of $V$.

### Linear Independence

#### Intuition
A set of vectors is linearly independent if no vector in the collection can be constructed as a linear combination of the remaining vectors. Every vector in an independent set provides a unique directional degree of freedom.

#### Formal Definition
A finite set of vectors $S = \{v_1, v_2, \dots, v_k\} \subset V$ is linearly independent if the vector equation:

$$\sum_{i=1}^k \alpha_i v_i = \alpha_1 v_1 + \alpha_2 v_2 + \dots + \alpha_k v_k = 0$$

holds if and only if all scalar coefficients are identically zero:

$$\alpha_1 = \alpha_2 = \dots = \alpha_k = 0$$

If there exists a scalar set with at least one non-zero coefficient $\alpha_i \neq 0$ satisfying the zero vector sum, $S$ is linearly dependent.

#### Practical Interpretation
In computer vision feature representations, linear dependence indicates redundancy. If a deep convolutional layer outputs a feature map tensor where certain channel vectors are linearly dependent on others, the network contains redundant parameters that can be pruned without reducing model capacity.

### Basis Vectors and Dimension

#### Intuition
A basis is a minimal set of non-redundant vectors that spans the entire vector space. It serves as an optimal coordinate system, allowing every point in the space to be uniquely identified by a single combination of basis vectors.

#### Formal Definition
A subset $B \subset V$ is a basis for a vector space $V$ if it satisfies two conditions:

1. **Linear Independence**: $B$ is a linearly independent set.
2. **Spanning Property**: $Span(B) = V$.

The dimension of $V$, written $\dim(V)$, is defined as the cardinality (number of elements) of its basis set $B$.

#### Unique Representation Theorem
Let $B = \{b_1, b_2, \dots, b_n\}$ be a basis for $V$. For every vector $v \in V$, there exists a unique ordered set of scalars $[c_1, c_2, \dots, c_n]^T \in F^n$ such that $v = \sum_{i=1}^n c_i b_i$.

## 4. Mathematics

### Proof: Uniqueness of Coordinate Representation
Let $V$ be a vector space over field $F$, and let $B = \{b_1, b_2, \dots, b_n\}$ be an ordered basis for $V$. Suppose a vector $v \in V$ can be expressed as a linear combination of basis vectors in two different ways using coordinate sets $\{c_1, c_2, \dots, c_n\}$ and $\{d_1, d_2, \dots, d_n\}$:

$$v = \sum_{i=1}^n c_i b_i \quad \text{and} \quad v = \sum_{i=1}^n d_i b_i$$

Subtracting the second representation from the first yields:

$$0 = v - v = \sum_{i=1}^n c_i b_i - \sum_{i=1}^n d_i b_i = \sum_{i=1}^n (c_i - d_i) b_i$$

Because $B$ is a basis, its constituent vectors $\{b_1, b_2, \dots, b_n\}$ are linearly independent by definition. Therefore, the only solution to this vector sum yielding the zero vector requires every scalar coefficient to be zero:

$$c_i - d_i = 0 \implies c_i = d_i \quad \forall i \in \{1,2,\dots,n\}$$

This confirms the coordinate representation relative to a basis is unique.

### Proof: Steinitz Exchange Lemma
The Steinitz Exchange Lemma is a fundamental result used to prove that all bases of a finite-dimensional vector space have the exact same number of elements.

#### Lemma Statement
Let $V$ be a vector space. Let $I = \{x_1, x_2, \dots, x_m\} \subset V$ be a linearly independent set of size $m$, and let $S = \{y_1, y_2, \dots, y_n\} \subset V$ be a spanning set for $V$ of size $n$. Then:
1. $m \le n$.
2. There exists a subset $S' \subseteq S$ containing $n - m$ vectors such that $I \cup S'$ spans $V$.

#### Step-by-Step Proof
Proceed by mathematical induction on $k \in \{0, 1, \dots, m\}$.

**Base Step ($k = 0$):**
The set of independent vectors to swap is empty ($I_0 = \emptyset$). Setting $S_0 = S$, the set $I_0 \cup S_0 = S$ spans $V$. The statement holds trivial truth.

**Induction Step:**
Assume that for $k < m$, we have replaced $k$ vectors from $S$ with vectors from $I$, such that the hybrid set $\{x_1, \dots, x_k, y_1, \dots, y_{n-k}\}$ spans $V$.
Consider the next independent vector $x_{k+1} \in I$. Because the hybrid set spans $V$, $x_{k+1}$ can be written as a linear combination of its elements:

$$x_{k+1} = \sum_{i=1}^k \alpha_i x_i + \sum_{j=1}^{n-k} \beta_j y_j \quad (\alpha_i, \beta_j \in F)$$

If all coefficients $\beta_j = 0$, then $x_{k+1} = \sum_{i=1}^k \alpha_i x_i$, which implies that $x_{k+1}$ is linearly dependent on $\{x_1, \dots, x_k\}$. This contradicts the assumption that $I$ is linearly independent.
Therefore, at least one coefficient $\beta_j \neq 0$. Without loss of generality, reorder the remaining $y$ vectors so that $\beta_1 \neq 0$. Solving for $y_1$ yields:

$$y_1 = \frac{1}{\beta_1} x_{k+1} - \sum_{i=1}^k \frac{\alpha_i}{\beta_1} x_i - \sum_{j=2}^{n-k} \frac{\beta_j}{\beta_1} y_j$$

This shows $y_1 \in Span(\{x_1, \dots, x_k, x_{k+1}, y_2, \dots, y_{n-k}\})$. Thus, $y_1$ can be replaced by $x_{k+1}$ while preserving the spanning property of the set.

Setting $S_{k+1} = \{y_2, \dots, y_{n-k}\}$, the set $\{x_1, \dots, x_{k+1}\} \cup S_{k+1}$ spans $V$. By induction, this exchange process can be repeated for all $m$ elements, requiring $n \ge m$.

#### Corollary: Invariance of Basis Dimension
Let $B_1$ and $B_2$ be two bases for a vector space $V$.

- Treating $B_1$ as an independent set and $B_2$ as a spanning set implies $|B_1| \le |B_2|$ via the Steinitz Exchange Lemma.
- Treating $B_2$ as an independent set and $B_1$ as a spanning set implies $|B_2| \le |B_1|$.

Therefore, $|B_1| = |B_2|$, proving that every basis of a vector space has the exact same dimension.

### Derivation: Rank-Nullity Theorem
Let $T : V \to W$ be a linear transformation from a finite-dimensional vector space $V$ to $W$.

#### Mathematical Statement
$$\dim(V) = \dim(Null(T)) + \dim(Range(T))$$
Where $\dim(Null(T))$ is the nullity and $\dim(Range(T))$ is the rank of linear mapping $T$.

#### Step-by-Step Proof
Let $k = \dim(Null(T))$ and $n = \dim(V)$. Choose an ordered basis for the nullspace $Null(T)$, denoted $u = \{u_1, u_2, \dots, u_k\}$.
By the Basis Extension Theorem (derived from the Steinitz Lemma), extend this independent set to form a complete basis for $V$:

$$B_V = \{u_1, \dots, u_k, v_1, v_2, \dots, v_r\} \quad \text{where } k+r = n$$

To complete the proof, we must show that $w = \{T(v_1), T(v_2), \dots, T(v_r)\}$ forms a basis for $Range(T)$, implying $\dim(Range(T)) = r = n - k$.

**Part 1: Proving $w$ Spans $Range(T)$**
Let $y \in Range(T)$. Then there exists $x \in V$ such that $T(x) = y$. Express $x$ in terms of the basis $B_V$:

$$x = \sum_{i=1}^k \alpha_i u_i + \sum_{j=1}^r \beta_j v_j$$

Applying linear transformation $T$:

$$y = T(x) = \sum_{i=1}^k \alpha_i T(u_i) + \sum_{j=1}^r \beta_j T(v_j)$$

Since $u_i \in Null(T)$, $T(u_i) = 0$ for all $i \in \{1,\dots,k\}$. The sum simplifies to:

$$y = \sum_{j=1}^r \beta_j T(v_j)$$

Thus, $w$ spans $Range(T)$.

**Part 2: Proving $w$ is Linearly Independent**
Set up the linear independence equation for $w$:

$$\sum_{j=1}^r \gamma_j T(v_j) = 0$$

By linearity of $T$:

$$T\left(\sum_{j=1}^r \gamma_j v_j\right) = 0$$

This implies that $\sum_{j=1}^r \gamma_j v_j \in Null(T)$. Since $\{u_1, \dots, u_k\}$ forms a basis for $Null(T)$, express this vector as a linear combination:

$$\sum_{j=1}^r \gamma_j v_j = \sum_{i=1}^k \delta_i u_i \implies \sum_{j=1}^r \gamma_j v_j - \sum_{i=1}^k \delta_i u_i = 0$$

Because $B_V = \{u_1, \dots, u_k, v_1, \dots, v_r\}$ is a basis for $V$, its elements are linearly independent. Thus, all scalar coefficients must equal zero:

$$\gamma_1 = \dots = \gamma_r = 0 \quad \text{and} \quad \delta_1 = \dots = \delta_k = 0$$

This confirms that $w = \{T(v_1), \dots, T(v_r)\}$ is linearly independent, making it a basis for $Range(T)$. Consequently, $\dim(Range(T)) = r$, yielding:

$$\dim(V) = k + r = \dim(Null(T)) + \dim(Range(T))$$

This completes the proof.

## 5. Complete Pipeline
In high-dimensional computer vision systems, extracting orthogonal bases and projecting feature maps onto linear subspaces follows a structured engineering workflow.

| Stage | Input Data | Process | Output | Primary Implementation Options |
| :--- | :--- | :--- | :--- | :--- |
| **1. Ingestion & Centering** | Raw Tensor $X \in \mathbb{R}^{N \times D}$ | Compute mean vector $\mu = \frac{1}{N} \sum X_i$; subtract mean to ensure zero-centered subspace. | Centered Matrix $\bar{X} \in \mathbb{R}^{N \times D}$ | PyTorch `torch.mean()`, NumPy broadcasting |
| **2. SVD Decomposition** | Centered Matrix $\bar{X}$ | Compute $U \Sigma V^T = SVD(\bar{X})$ to extract singular values and right singular vectors. | Matrices $U, \Sigma, V^T$ | PyTorch `torch.linalg.svd(full_matrices=False)` |
| **3. Numerical Conditioning** | Singular Values $\Sigma$ | Evaluate condition number $\kappa = \frac{\sigma_{\max}}{\sigma_{\min}}$; identify rank via tolerance threshold $\epsilon \cdot \sigma_1$. | Effective Rank $r$, Filtered Indices | IEEE float64 precision screening |
| **4. Subspace Truncation** | Singular Vectors $V^T$, Rank $r$ | Truncate right singular vectors to $r$ components, yielding a candidate orthogonal basis set. | Candidate Basis Matrix $B_r \in \mathbb{R}^{D \times r}$ | Slice operations `V[:, :r]` |
| **5. Basis Refinement** | Basis $B_r$ | Execute Modified Gram-Schmidt or Pivoted QR to enforce strict orthonormality under floating-point precision. | Orthonormal Basis $Q \in \mathbb{R}^{D \times r}$ | Modified Gram-Schmidt routine, `torch.linalg.qr()` |
| **6. Latent Coordinate Projection** | Centered Matrix $\bar{X}$, Basis $Q$ | Map high-dimensional data onto the extracted basis set: $Z = \bar{X} Q$. | Low-Dim Coordinates $Z \in \mathbb{R}^{N \times r}$ | Gemm operations `torch.matmul(X, Q)` |
| **7. Reconstruction Metrics** | Coordinates $Z$, Basis $Q$, Matrix $\bar{X}$ | Reconstruct estimates $\hat{X} = Z Q^T$; compute Frobenius residual error $\|\bar{X} - \hat{X}\|_F$. | Loss Error Scalar | Tensor norm `torch.norm(X - X_hat, p='fro')` |

The detailed processing sequence flows directly across these stages:

The raw matrix $X$ is first zero-centered across all samples to ensure that extracted basis vectors represent true axes of variance rather than constant spatial offsets. The centered matrix $\bar{X}$ undergoes Singular Value Decomposition (SVD), decomposing it into orthogonal left/right singular vectors and singular values.

Before selecting basis vectors, the system evaluates the singular value spectrum to measure the matrix condition number $\kappa(\bar{X}) = \frac{\sigma_{\max}}{\sigma_{\min}}$. Singular values below a threshold (such as $\epsilon \cdot \sigma_1$, where $\epsilon \approx 10^{-7}$ in single precision) indicate linear dependencies and are discarded to protect against ill-conditioning. The remaining $r$ vectors are extracted from $V$ to form the subspace basis.

Because machine precision errors accumulate during matrix operations, the extracted basis matrix undergoes a Modified Gram-Schmidt or Householder QR factorization step. This step forces the columns to satisfy strict orthonormality ($Q^T Q = I$) within floating-point tolerance. Finally, the dataset is projected onto this basis to produce compressed coordinates $Z$, and the reconstruction error $\|\bar{X} - Z Q^T\|_F$ is calculated to confirm subspace fidelity.

## 6. Algorithms

### Algorithm 1: Classical Gram-Schmidt (CGS)
Classical Gram-Schmidt constructs an orthonormal basis $\{q_1, \dots, q_n\}$ from a linearly independent set $\{v_1, \dots, v_n\}$ by iteratively subtracting vector projections.

#### Execution Workflow
For each vector $v_k$ ($k = 1, \dots, n$):
1. Initialize $u_k = v_k$.
2. For $j = 1, \dots, k - 1$, compute scalar projection $r_{jk} = \langle q_j, v_k \rangle$.
3. Subtract projections from $u_k$: $u_k = u_k - \sum_{j=1}^{k-1} r_{jk} q_j$.
4. Compute norm $r_{kk} = \|u_k\|_2$.
5. Normalize: $q_k = \frac{u_k}{r_{kk}}$.

#### Complexity Analysis
- **Time Complexity**: $O(m n^2)$ floating-point operations for an $m \times n$ matrix.
- **Space Complexity**: $O(mn)$ memory storage for the output orthonormal matrix $Q$.

#### Failure Mode
Classical Gram-Schmidt is numerically unstable. In finite-precision floating-point arithmetic, computing inner products relative to the un-updated vector $v_k$ allows rounding errors to accumulate rapidly, leading to a severe loss of orthogonality ($\|Q^T Q - I\|_F \gg 0$) when processing ill-conditioned matrices.

### Algorithm 2: Modified Gram-Schmidt (MGS)
Modified Gram-Schmidt rearranges projection steps to immediately update remaining candidate vectors after each new basis vector is computed, dramatically improving numerical stability.

#### Modified Gram-Schmidt Algorithm:
1. Copy input matrix `V (m x n)` into working matrix `V_work`.
2. For $k = 1$ to $n$:
    a. Compute norm $r_{kk} = \|V\_work[:, k]\|_2$.
    b. Normalize: $Q[:, k] = V\_work[:, k] / r_{kk}$.
    c. For $j = k + 1$ to $n$:
        i. Compute projection scalar $r_{kj} = \langle Q[:, k], V\_work[:, j] \rangle$.
        ii. Update downstream vector: $V\_work[:, j] = V\_work[:, j] - r_{kj} \cdot Q[:, k]$.

#### Complexity & Stability Analysis
- **Time Complexity**: $O(m n^2)$ floating-point operations.
- **Space Complexity**: $O(mn)$ memory storage.
- **Advantage**: Significantly limits rounding error accumulation, maintaining far lower orthogonality loss compared to CGS under identical floating-point precision.

### Algorithm 3: Householder Reflector QR Factorization
Householder reflections transform a matrix $A$ into an upper triangular matrix $R$ using orthogonal reflection matrices $H_i$. This approach completely avoids orthogonalization drift and is backward stable.

#### Mathematical Transformation
For column vector $x$, construct an elementary Householder matrix $H = I - 2\frac{v v^T}{v^T v}$ that reflects $x$ onto a scalar multiple of the standard basis vector $e_1 = [1, 0, \dots, 0]^T$:

$$v = x + \text{sign}(x_1) \|x\|_2 e_1$$

Applying $H_1 A$ zeroes out all entries below the diagonal in the first column. Repeating this step across successive submatrices converts $A$ into upper triangular form $R = H_n \dots H_2 H_1 A$, where $Q = (H_1 H_2 \dots H_n)^T$ forms an orthonormal basis set.

## 7. Code Walkthrough
This section provides complete Python implementations comparing Classical Gram-Schmidt, Modified Gram-Schmidt, Householder QR Factorization, and SVD-based Subspace Truncation.

```python
import torch
import numpy as np
import timm
from typing import Tuple, Dict

def classical_gram_schmidt(V: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes QR factorization using Classical Gram-Schmidt (CGS).
    Demonstrates numerical instability on ill-conditioned inputs.
    
    Args:
        V: Tensor of shape (M, N) containing candidate vectors in columns.
        
    Returns:
        Q: Orthonormal matrix of shape (M, N).
        R: Upper triangular coefficient matrix of shape (N, N).
    """
    m, n = V.shape
    Q = torch.zeros((m, n), dtype=V.dtype, device=V.device)
    R = torch.zeros((n, n), dtype=V.dtype, device=V.device)
    
    for k in range(n):
        v_k = V[:, k].clone()
        for j in range(k):
            # CGS Flaw: Computes inner product with uncorrected original column V[:, k]
            R[j, k] = torch.dot(Q[:, j], V[:, k])
            v_k = v_k - R[j, k] * Q[:, j]
            
        R[k, k] = torch.norm(v_k, p=2)
        if R[k, k] < 1e-12:
            raise ValueError(f"Linear dependency detected at column index {k}")
        Q[:, k] = v_k / R[k, k]
        
    return Q, R


def modified_gram_schmidt(V: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes QR factorization using Modified Gram-Schmidt (MGS).
    Provides superior numerical stability by orthogonalizing downstream vectors immediately.
    """
    m, n = V.shape
    V_work = V.clone()
    Q = torch.zeros((m, n), dtype=V.dtype, device=V.device)
    R = torch.zeros((n, n), dtype=V.dtype, device=V.device)
    
    for k in range(n):
        R[k, k] = torch.norm(V_work[:, k], p=2)
        if R[k, k] < 1e-12:
            raise ValueError(f"Linear dependency detected at column index {k}")
            
        Q[:, k] = V_work[:, k] / R[k, k]
        
        # MGS Fix: Immediately subtract projection from remaining unnormalized columns
        for j in range(k + 1, n):
            R[k, j] = torch.dot(Q[:, k], V_work[:, j])
            V_work[:, j] = V_work[:, j] - R[k, j] * Q[:, k]
            
    return Q, R


def householder_qr(A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes QR factorization using Householder Reflections.
    Guarantees backward stability and prevents orthogonality drift.
    """
    m, n = A.shape
    R = A.clone()
    Q = torch.eye(m, dtype=A.dtype, device=A.device)
    
    for k in range(min(m, n)):
        x = R[k:, k]
        e1 = torch.zeros_like(x)
        e1[0] = 1.0
        
        alpha = torch.norm(x, p=2)
        if alpha == 0:
            continue
            
        # Select sign to avoid catastrophic cancellation during vector addition
        sign = 1.0 if x[0] >= 0 else -1.0
        v = x + sign * alpha * e1
        v = v / torch.norm(v, p=2)
        
        # Apply Householder reflection to working upper triangular matrix R
        R[k:, k:] = R[k:, k:] - 2.0 * torch.outer(v, torch.matmul(v, R[k:, k:]))
        
        # Accumulate reflection matrix into orthogonal matrix Q
        Q[:, k:] = Q[:, k:] - 2.0 * torch.matmul(Q[:, k:], torch.outer(v, v))
        
    return Q[:, :n], R[:n, :n]


def extract_vit_subspace_basis(model_name: str, dummy_input: torch.Tensor, target_rank: int) -> Dict[str, torch.Tensor]:
    """
    Extracts high-dimensional token embeddings from a Vision Transformer (ViT)
    and projects them onto a numerically stable orthonormal subspace basis.
    """
    model = timm.create_model(model_name, pretrained=False).eval()
    
    # Extract feature representations from ViT patch embeddings
    with torch.no_grad():
        features = model.forward_features(dummy_input)  # Shape: (Batch, Num_Tokens, Embedding_Dim)
        
    flattened_features = features.reshape(-1, features.shape[-1])  # Shape: (N_samples, D_dim)
    centered_features = flattened_features - torch.mean(flattened_features, dim=0, keepdim=True)
    
    # Evaluate numerical condition number via SVD
    U, S, Vh = torch.linalg.svd(centered_features, full_matrices=False)
    cond_num = S[0] / S[-1]
    
    # Truncate basis vectors to specified rank
    basis_vectors = Vh[:target_rank, :].T  # Shape: (D_dim, target_rank)
    
    # Re-orthogonalize using MGS to ensure strict orthonormality under FP32
    Q_basis, _ = modified_gram_schmidt(basis_vectors)
    
    # Compute low-dimensional coordinate representations
    coordinates = torch.matmul(centered_features, Q_basis)
    reconstructed = torch.matmul(coordinates, Q_basis.T)
    reconstruction_error = torch.norm(centered_features - reconstructed, p='fro') / torch.norm(centered_features, p='fro')
    
    return {
        "condition_number": cond_num,
        "orthonormal_basis": Q_basis,
        "latent_coordinates": coordinates,
        "relative_reconstruction_error": reconstruction_error
    }
```

### Technical Code Analysis
- `R[j, k] = torch.dot(Q[:, j], V[:, k])`: In Classical Gram-Schmidt, inner products are calculated relative to uncorrected original columns `V[:, k]`. If $V$ contains near-parallel vectors, rounding errors degrade orthogonality rapidly.
- `V_work[:, j] = V_work[:, j] - R[k, j] * Q[:, k]`: Modified Gram-Schmidt immediately subtracts component projections from all downstream candidate vectors `V_work[:, j]`. This orthogonalizes remaining vectors against the current basis element, minimizing floating-point error propagation.
- `sign = 1.0 if x[0] >= 0 else -1.0`: Choosing the reflection sign during Householder vector construction prevents catastrophic cancellation when subtracting near-equal floating-point values.
- `extract_vit_subspace_basis`: Demonstrates real-world feature extraction using PyTorch and timm. High-dimensional patch embeddings from a Vision Transformer are centered, screened for ill-conditioning, and projected onto an orthogonal subspace basis.

## 8. Engineering Perspective
Deploying vector space operations in production systems requires managing trade-offs between numerical stability, hardware execution latency, memory bandwidth, and precision limits.

| Metric / Consideration | FP16 Half Precision | BF16 Bfloat16 | FP32 Single Precision | FP64 Double Precision |
| :--- | :--- | :--- | :--- | :--- |
| **Mantissa Precision** | 10 bits ($\approx 3$ decimal digits) | 7 bits ($\approx 2$ decimal digits) | 23 bits ($\approx 7$ decimal digits) | 52 bits ($\approx 16$ decimal digits) |
| **Dynamic Range** | $6.1\times 10^{-5} \dots 6.5\times 10^4$ | $1.17\times 10^{-38} \dots 3.39\times 10^{38}$ | $1.17\times 10^{-38} \dots 3.40\times 10^{38}$ | $2.22\times 10^{-308} \dots 1.79\times 10^{308}$ |
| **Orthogonality Drift** | Severe failure; invalid basis generation. | Extremely high breakdown risks. | Low drift; standard for real-time applications. | Virtually zero drift; numerical gold standard. |
| **GPU Memory Bandwidth** | 2× memory throughput vs FP32. | 2× memory throughput vs FP32. | Baseline bandwidth profile. | 0.5× memory throughput vs FP32. |
| **Production Context** | Fast model forward passes only. | Mixed-precision training. | Production inference & computer vision pipelines. | Offline calibration, matrix conditioning checks. |

### GPU Acceleration and Memory Layouts
Executing orthogonalizations iteratively over small dimensions on a GPU introduces significant latency due to kernel launch overheads. Native PyTorch and CUDA operations call high-performance libraries (cuSOLVER, MAGMA) internally.

To maximize hardware throughput on CUDA architectures:

- **Memory Contiguity**: Matrices must be stored in contiguous memory layouts (`tensor.contiguous()`) to ensure coalesced DRAM memory accesses during matrix-vector operations.
- **Batched Executions**: Replace sequential loop iterations with batched linear algebra primitives (e.g., `torch.linalg.qr(A)` or `torch.linalg.svd(A)`), allowing CUDA drivers to launch highly parallelized GEMM (General Matrix Multiply) operations across SIMD tensor cores.

## 9. Computer Vision Perspective
Vector space principles directly underpin spatial representations, feature projections, and loss metrics across major computer vision paradigms.

**Vision Feature Vector Pipeline:**
`Image Tensor (C x H x W) ──► Conv/ViT Projection ──► High-Dim Feature Space ──► Subspace Alignment ──► Metric Distance`

### Image Representation as Continuous Function Spaces
An image is fundamentally a continuous function $I(x,y) : \Omega \subset \mathbb{R}^2 \to \mathbb{R}^C$ mapping spatial coordinates to color channel intensities. Because the set of square-integrable functions $L^2(\Omega)$ forms an infinite-dimensional Hilbert vector space, any image can be decomposed into an infinite series relative to a set of orthogonal basis functions:

$$I(x,y) = \sum_{u=-\infty}^{\infty} \sum_{v=-\infty}^{\infty} c_{u,v} \phi_{u,v}(x,y)$$

Where $\phi_{u,v}(x,y) = e^{i 2\pi (ux+vy)}$ represents the complex exponential Fourier basis set.

### Positional Encodings in Vision Transformers and NeRFs
Because Vision Transformers process image patches as an unordered set, spatial relationships must be explicitly injected using positional encoding vectors drawn from continuous basis functions. In Neural Radiance Fields (NeRF) and continuous coordinate networks, low-dimensional spatial positions $(x,y,z) \in \mathbb{R}^3$ are projected into high-dimensional Fourier basis spaces to overcome the low-frequency spectral bias of MLPs:

$$\gamma(p) = [\sin(2^0 \pi Bp), \cos(2^0 \pi Bp), \dots, \sin(2^{L-1} \pi Bp), \cos(2^{L-1} \pi Bp)]^T$$

Where $B$ is a Gaussian random matrix defining the directional frequency basis vectors.

### Disentangled Attributes in StyleGAN Latent Spaces
Generative Adversarial Networks (StyleGAN) map random noise into a continuous latent vector space $W \subset \mathbb{R}^{512}$. Applying Principal Component Analysis (PCA) to latent vectors identifies orthogonal basis directions corresponding to distinct visual attributes (such as pose, lighting, or facial expression):

$$w_{\text{edit}} = w_{\text{original}} + \sum_k \alpha_k u_k$$

Enforcing orthogonality across these basis vectors $u_k$ ensures that adjusting one visual property leaves unassociated attributes unchanged.

## 10. Research Perspective

### Historical Landmarks and Breakthroughs
- **Grassmann (1862)**: Formulated the algebraic foundations of linear independence, span, and dimensionality in *Ausdehnungslehre*.
- **Steinitz (1913)**: Published the Exchange Lemma, proving that dimension is an invariant property across all possible bases of a vector space.
- **Golub & Kahan (1965)**: Developed numerically stable algorithms for Singular Value Decomposition (SVD), unlocking reliable basis extraction in numerical computation.
- **Vaswani et al. (2017)**: Introduced sinusoidal positional encoding vectors to capture spatial ordering in Transformer architectures.
- **Tancik et al. (2020)**: Proved that projecting coordinate inputs into Fourier feature basis spaces enables neural networks to represent fine spatial detail.

### Contemporary Frontiers and Open Problems
Current research explores non-Euclidean vector representations, low-rank model updates, and manifold alignment:

- **Low-Rank Adaptation (LoRA)**: Parameter-efficient fine-tuning of foundation models constrains weight updates $\Delta W \in \mathbb{R}^{d \times k}$ to low-rank subspaces via factorization $B \cdot A$, where $r \ll \min(d, k)$.
- **Orthogonal Fine-Tuning (OFT)**: Preserves semantic relationships during model adaptation by applying orthogonal transformations $R \in SO(n)$ directly to pre-trained weight spaces, maintaining pair-wise vector distances.
- **Riemannian Manifold Embeddings**: Extending linear vector space operations to curved non-Euclidean manifolds (e.g., hyperbolic spaces) to better model hierarchical visual concepts.

## 11. Industry Perspective
Large-scale commercial applications rely on high-dimensional vector representations to power visual search engines, person re-identification systems, and automated content moderation platforms.

**Production Architecture:**
`Camera Streams ──► TensorRT Encoder ──► Feature Vector ──► Product Quantization ──► Faiss Subspace Search ──► Match Result`

### Subspace Indexing and Vector Databases
Industrial vector search engines (such as Faiss, Milvus, or Qdrant) index billions of high-dimensional embeddings using Product Quantization (PQ). PQ reduces memory footprint by decomposing high-dimensional vector spaces into coarse orthogonal subspaces:

$$\mathbb{R}^D = \mathbb{R}^{d_1} \times \mathbb{R}^{d_2} \times \dots \times \mathbb{R}^{d_m} \quad (d_i = D/m)$$

Sub-vectors within each subspace are quantized relative to local cluster basis codebooks, enabling fast similarity search with minimal memory overhead.

### Feature Drift and Subspace Monitoring
In production computer vision pipelines, changes in lighting, camera hardware, or environment cause input feature distributions to drift over time. System health can be monitored by computing the Grassmannian distance between the orthonormal basis spanning historic embeddings $Q_{\text{ref}}$ and the basis spanning current production data $Q_{\text{prod}}$:

$$d_{\text{Grassmann}}(Q_{\text{ref}}, Q_{\text{prod}}) = \sqrt{r - \sum_{i=1}^r \cos^2(\theta_i)}$$

Where $\theta_i$ represents the principal angles between the two subspaces. A rising Grassmannian distance alerts engineers to feature drift, triggering automated model retraining pipelines.

## 12. Comparison With Alternatives
Different basis representations offer distinct trade-offs across orthogonality, computational complexity, and data adaptability.

| Basis Type | Construction Strategy | Orthogonality | Data Adaptability | Primary Computer Vision Applications |
| :--- | :--- | :--- | :--- | :--- |
| **Standard Canonical Basis** | Unit vectors $e_i = [0,\dots,1,\dots,0]^T$ | Strictly Orthogonal | Fixed / Static | Pixel arrays, one-hot category representations |
| **Fourier Basis Functions** | Sinusoids $e^{i 2\pi (ux+vy)}$ | Strictly Orthogonal | Fixed / Static | NeRF coordinate encodings, spatial frequency filtering |
| **Wavelet Basis Functions** | Shifted and scaled wave packets | Strictly Orthogonal | Semi-Fixed | Image compression (JPEG 2000), multi-scale edge detection |
| **Empirical Basis (PCA/SVD)** | Eigenvectors of covariance matrix $X^T X$ | Strictly Orthogonal | Fully Data-Driven | Eigenfaces, latent space dimensionality reduction |
| **Learned Deep Basis Sets** | Optimized via gradient backpropagation | Non-Orthogonal | Fully Data-Driven | Vision Transformer patch projections, contrastive embeddings (CLIP) |

## 13. Edge Cases
- **Rank Deficiency** ($r < \min(m,n)$): Occurs when candidate vectors contain exact linear dependencies. Standard matrix inversion fails completely ($A^{-1}$ does not exist).
  - *Remediation*: Evaluate rank via SVD or pivoted QR decomposition, and compute pseudoinverses using non-zero singular values ($A^\dagger = V \Sigma^\dagger U^T$).
- **Severe Ill-Conditioning** ($\kappa(A) > 10^7$): When candidate vectors are near-parallel, rounding errors cause catastrophic loss of orthogonality in single-precision arithmetic.
  - *Remediation*: Perform orthogonalization steps in double precision (FP64) or switch from Classical Gram-Schmidt to Householder QR factorization.
- **Zero-Vector Inclusion**: A set containing the zero vector $0$ is automatically linearly dependent.
  - *Remediation*: Strip zero-norm vectors during preprocessing before running orthogonalization.

## 14. Common Mistakes
- **Confusing Orthogonality with Linear Independence**: Orthogonal non-zero vectors are always linearly independent. However, linearly independent vectors are not necessarily orthogonal.
- **Neglecting Data Centering before Basis Extraction**: Computing PCA or SVD basis vectors without zero-centering the input dataset ($\bar{X} = X - \mu$) causes the first extracted component to capture the mean offset rather than the true axis of maximum variance.
- **Executing Naive Gram-Schmidt in Mixed Precision**: Running Classical Gram-Schmidt using FP16 or BF16 formats causes severe numerical breakdown, producing non-orthogonal basis vectors.

## 15. Mental Models
- **The Coordinate Grid Stretch & Skew Model**: Imagine a standard 2D Cartesian grid printed on a flexible rubber sheet. Changing to a non-orthogonal basis is equivalent to stretching and skewing the grid lines. While the coordinate axes are no longer perpendicular, every point on the sheet can still be uniquely identified by the intersection of these skewed grid lines.
- **The Shadow Projection Model**: Linear independence means that no vector in a set can be matched by the "shadow" (projection) cast by the remaining vectors. If adding a new vector casts no new directional shadow, it provides no new spatial information and is linearly dependent.

## 16. Interview Preparation

**Beginner Level**
> **Q**: What are the necessary and sufficient conditions for a set of vectors to form a basis for a vector space $V$?
> **A**: The vector set must satisfy two conditions: it must be linearly independent (no vector can be constructed as a linear combination of the others) and it must span the space $V$ (every vector in $V$ can be expressed as a linear combination of the set).

**Intermediate Level**
> **Q**: Prove that any set of non-zero pairwise orthogonal vectors is linearly independent.
> **A**: Let $\{v_1, v_2, \dots, v_k\}$ be non-zero vectors satisfying $\langle v_i, v_j \rangle = 0$ for $i \neq j$ and $\langle v_i, v_i \rangle > 0$. Consider the linear combination:
> $$\alpha_1 v_1 + \alpha_2 v_2 + \dots + \alpha_k v_k = 0$$
> Take the inner product of both sides with an arbitrary vector $v_m$ ($1 \le m \le k$):
> $$\langle \sum_{i=1}^k \alpha_i v_i, v_m \rangle = \langle 0, v_m \rangle = 0$$
> Expanding using linearity of the inner product:
> $$\sum_{i=1}^k \alpha_i \langle v_i, v_m \rangle = 0$$
> Because $\langle v_i, v_m \rangle = 0$ for all $i \neq m$, the summation simplifies to:
> $$\alpha_m \langle v_m, v_m \rangle = 0$$
> Since $v_m \neq 0$, its inner product $\langle v_m, v_m \rangle > 0$. Therefore, $\alpha_m = 0$. Since this holds for every $m \in \{1, \dots, k\}$, all scalar coefficients must equal zero, proving linear independence.

**Advanced Level**
> **Q**: Why does Classical Gram-Schmidt suffer from severe numerical instability in finite-precision floating-point arithmetic, and how does Modified Gram-Schmidt address this limitation?
> **A**: Classical Gram-Schmidt projects candidate vector $v_k$ against uncorrected basis vectors $q_j$, allowing floating-point rounding errors to accumulate rapidly across iterations. Modified Gram-Schmidt immediately updates all remaining un-normalized vectors by subtracting projections onto the newly computed basis vector $q_k$. This step-by-step orthogonalization prevents error propagation, ensuring superior numerical stability under finite precision.

**Senior Engineer Level**
> **Q**: How would you design a numerically stable, real-time feature subspace projection module for an ill-conditioned streaming vision pipeline?
> **A**: The pipeline should run in double precision (FP64) during offline calibration to evaluate matrix condition numbers $\kappa(A) = \frac{\sigma_{\max}}{\sigma_{\min}}$ via SVD. Singular values falling below a relative tolerance ($\epsilon \cdot \sigma_1$) are truncated to eliminate rank deficiency. Subspace basis matrices are factorized using Householder reflections or Modified Gram-Schmidt to enforce strict orthonormality ($Q^T Q = I$). For real-time execution, the precomputed orthonormal basis $Q$ is converted to single precision (FP32) and deployed using batched GEMM operations on GPU tensor cores.

**Research Scientist Level**
> **Q**: How do Random Fourier Features overcome the spectral bias of coordinate MLPs in implicit neural representations?
> **A**: Standard MLPs exhibit a spectral bias that causes them to learn low-frequency functions rapidly while taking exceptionally long to fit high-frequency details. Mapping input coordinates $p \in \mathbb{R}^d$ through a random Gaussian Fourier basis matrix $B$ transforms low-dimensional inputs into a high-dimensional sinusoidal basis space. This projection shifts the spectrum of the Neural Tangent Kernel (NTK) toward higher frequencies, enabling coordinate networks to fit fine geometric details efficiently.

## 17. Research Paper Reading Guide
When evaluating linear algebra formulations in computer vision research papers:
- **Check Subspace Assumptions**: Verify whether latent feature spaces assume strict orthonormality ($Q^T Q = I$). If non-orthogonal bases are used without explicit regularization, latent editing operations will likely suffer from channel cross-talk.
- **Validate Dimensional Bounds**: Cross-reference dimensional claims against the Steinitz Exchange Lemma. If a paper claims to extract $N$ independent visual concepts using a feature bottleneck of dimension $M < N$ without non-linear activations, the claim is mathematically invalid.
- **Inspect Precision & Implementations**: Look for implementation details regarding precision formats (FP32 vs FP64) and matrix conditioning during orthogonalization steps. Authors often hide numerical stabilization tricks (such as adding small identity perturbations $\epsilon I$) in their code repositories.

## 18. Practical Applications
- **Eigenfaces & Face Recognition**: Projecting high-dimensional facial images ($\mathbb{R}^{1024 \times 1024}$) onto a low-dimensional orthonormal basis set derived via PCA, enabling fast and robust facial matching.
- **Sinusoidal Positional Encodings in Vision Transformers**: Injecting spatial order into patch embeddings by mapping patch coordinates onto continuous trigonometric basis functions.
- **Implicit Scene Representation (NeRFs)**: Using Fourier feature basis projections to map 3D spatial coordinates into high-dimensional frequency spaces for view synthesis.
- **Visual Search and Retrieval Engines**: Using Product Quantization (PQ) to decompose high-dimensional feature embeddings into orthogonal subspaces, powering real-time image retrieval across billion-scale databases.

## 19. Summary

### Key Takeaways
- **Axiomatic Foundations**: A vector space is defined by its closure properties under addition and scalar multiplication, decoupling geometric and analytical operations from specific coordinate implementations.
- **Basis & Dimension Invariance**: A basis is a minimal spanning set of linearly independent vectors. By the Steinitz Exchange Lemma, all bases of a given vector space share the exact same cardinality (dimension).
- **Numerical Stability**: Classical Gram-Schmidt is numerically unstable in finite-precision arithmetic. Modified Gram-Schmidt and Householder QR factorizations must be used in production code to prevent orthogonality drift.
- **Computer Vision Integration**: Modern vision architectures use basis projections for positional encodings, latent space disentanglement, and efficient subspace search.

### Important Formulas
- $\sum_{i=1}^k \alpha_i v_i = 0 \iff \alpha_1 = \dots = \alpha_k = 0$ (Linear Independence)
- $u_k = v_k - \sum_{j=1}^{k-1} \langle q_j, v_k \rangle q_j, \quad q_k = \frac{u_k}{\|u_k\|_2}$ (Gram-Schmidt)
- $\kappa(A) = \frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}$ (Condition Number)
- $\dim(Null(A)) + \dim(Col(A)) = n$ (Rank-Nullity Theorem)

### Algorithm Selection Matrix
| Objective / Scenario | Recommended Algorithm | Complexity | Key Advantage |
| :--- | :--- | :--- | :--- |
| **Fast Subspace Projection** | Modified Gram-Schmidt (MGS) | $O(mn^2)$ | Simple implementation with low orthogonality drift. |
| **Numerically Robust QR** | Householder Reflection QR | $O(mn^2)$ | Guaranteed backward stability; zero orthogonality drift. |
| **Rank Deficient Matrix Factorization** | Pivoted QR / Truncated SVD | $O(mn^2)$ | Reliably identifies linear dependencies and effective rank. |
| **Large-Scale Streaming Projection** | Batched GPU SVD (`torch.linalg.svd`) | $O(mn^2)$ | Highly optimized for parallel execution on CUDA tensor cores. |

### Practical Engineering Checklist
- [ ] Zero-center input data matrices ($\bar{X} = X - \mu$) prior to extracting empirical basis vectors.
- [ ] Inspect matrix condition numbers $\kappa(A) = \frac{\sigma_{\max}}{\sigma_{\min}}$ before performing matrix inversion or orthogonalization.
- [ ] Use Modified Gram-Schmidt or Householder QR instead of Classical Gram-Schmidt in production code.
- [ ] Run matrix conditioning and rank evaluations in FP64 double precision, converting to FP32 for real-time inference execution.
- [ ] Ensure tensors are laid out in contiguous memory (`tensor.contiguous()`) to maximize GPU memory bandwidth during batched linear algebra operations.

## A good read

* [Steinitz exchange lemma - Grokipedia](https://www.google.com/search?q=Steinitz+exchange+lemma+-+Grokipedia) - *grokipedia.com*
* [Who first proved that the dimension of a vector space is unique? - MathOverflow](https://www.google.com/search?q=Who+first+proved+that+the+dimension+of+a+vector+space+is+unique%3F+-+MathOverflow) - *mathoverflow.net*
* [114 Linear Algebra Interview Questions & Answers (2026) | TechPrep](https://www.google.com/search?q=114+Linear+Algebra+Interview+Questions+%26+Answers+%282026%29+%7C+TechPrep) - *techprep.app*
* [List of numerical analysis topics - Grokipedia](https://www.google.com/search?q=List+of+numerical+analysis+topics+-+Grokipedia) - *grokipedia.com*
* [Dimension theorem for vector spaces - Wikipedia](https://www.google.com/search?q=Dimension+theorem+for+vector+spaces+-+Wikipedia) - *en.wikipedia.org*
* [Publications - Center for Research in Computer Vision - University of Central Florida](https://www.google.com/search?q=Publications+-+Center+for+Research+in+Computer+Vision+-+University+of+Central+Florida) - *crcv.ucf.edu*
* [Daily Papers - Hugging Face](https://www.google.com/search?q=Daily+Papers+-+Hugging+Face) - *huggingface.co*
* [Basis of a linear space - StatLect](https://www.google.com/search?q=Basis+of+a+linear+space+-+StatLect) - *statlect.com*
* [Basis (linear algebra) - Wikipedia](https://www.google.com/search?q=Basis+%28linear+algebra%29+-+Wikipedia) - *en.wikipedia.org*
* [Proof of the Uniqueness of Dimension of a Vector Space - Math Stack Exchange](https://www.google.com/search?q=Proof+of+the+Uniqueness+of+Dimension+of+a+Vector+Space+-+Math+Stack+Exchange) - *math.stackexchange.com*
* [Batched symeig and qr are very slow on GPU #22573 - GitHub](https://www.google.com/search?q=Batched+symeig+and+qr+are+very+slow+on+GPU+%2322573+-+GitHub) - *github.com*
* [Numerical linear algebra - Stat 243](https://www.google.com/search?q=Numerical+linear+algebra+-+Stat+243) - *stat243.berkeley.edu*
* [A Matrix-Free Galerkin Multigrid Solver and Failure-Mode Screen for Single-GPU 3D SIMP Linear Systems - arXiv](https://www.google.com/search?q=A+Matrix-Free+Galerkin+Multigrid+Solver+and+Failure-Mode+Screen+for+Single-GPU+3D+SIMP+Linear+Systems+-+arXiv) - *arxiv.org*
* [[2212.09102] Face Generation and Editing with StyleGAN: A Survey - ar5iv](https://www.google.com/search?q=%5B2212.09102%5D+Face+Generation+and+Editing+with+StyleGAN%3A+A+Survey+-+ar5iv) - *ar5iv.labs.arxiv.org*
