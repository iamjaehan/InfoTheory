function pF_next = finder_belief_dirichlet(pF_prev, pH_prev, ~, eta, alpha0)

    if nargin<4 || isempty(eta),    eta = 0.2; end
    if nargin<5 || isempty(alpha0), alpha0 = 1e-3; end

    persistent counts
    if isempty(counts) || numel(counts) ~= numel(pF_prev)
        counts = alpha0 * ones(numel(pF_prev),1);
    end

    % 1) sample s
    s_idx = sample_categorical(pH_prev);

    % 2) Update count
    counts(s_idx) = counts(s_idx) + 1;

    % 3) Estimate p
    p_hat = counts / sum(counts);

    % 4) 완만한 동화: pF <- (1-eta) pF + eta * p_hat
    pF_next = (1-eta)*pF_prev + eta*p_hat;
    pF_next = max(pF_next,0); 
    pF_next = pF_next / sum(pF_next);
end

function idx = sample_categorical(p)
    r = rand; c = cumsum(p(:)/sum(p));
    idx = find(r <= c, 1, 'first');
end
