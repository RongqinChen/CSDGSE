
Assume the hierarchy of high-order connected components has orders $k_h, k_{h-1}, ..., k_1$, where $k_h$ is the highest order and $k_1$ is the lowest order greater than 0.

1. $k_h$-Order Connected Component Encoding
    a. Initial Pair Encoding
    b. Pair Updating
2. $k_{h-1}$-Order Connected Component Encoding
    a. Initialize pairs using distance features and features from higher-order connected components
    b. Pair Updating
    c. Update higher-order connected components with readout
3. Lower Order Connected Component Encoding
    a. Follow the same procedure as above to encode down to $k_1$-order connected components
4. Final Block
    a. Update $k_1$-order connected components with readout
    b. If the graph consists of multiple connected components, update them with readout
    c. Perform graph-level updating with readout
