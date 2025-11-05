function out = alternating_update_mismatch(pF0, pH0, K, N, hider_update_fn, finder_belief_update_fn)
% Alternating Update with mismatched priors.
% pF: Finder belief (입력은 pF0)
% pH: Hider truth  (입력은 pH0)
% hider_update_fn(depths, pH_prev) -> pH_next
% finder_belief_update_fn(pF_prev, pH_prev, depths) -> pF_next

    if nargin<5 || isempty(hider_update_fn)
        hider_update_fn = @(depths,pH_prev) pH_prev; % no-op
    end
    if nargin<6 || isempty(finder_belief_update_fn)
        finder_belief_update_fn = @(pF_prev,pH_prev,depths) pF_prev; % no-op
    end

    pF = ensure_prob_vec(pF0, N);
    pH = ensure_prob_vec(pH0, N);

    pF_hist = zeros(N, K+1); pF_hist(:,1)=pF;
    pH_hist = zeros(N, K+1); pH_hist(:,1)=pH;
    depths_hist = zeros(N, K);
    Etau = zeros(K,1);

    for k=1:K
        % 1) Finder policy under current belief pF
        depths = finder_depths_greedy(pF, N);   % d_{pF}(s)
        depths_hist(:,k) = depths;

        % 2) Measure expected queries against *true* pH
        Etau(k) = sum(pH .* depths);

        % 3) Hider updates true distribution
        pH = hider_update_fn(depths, pH);
        pH = ensure_prob_vec(pH, N);

        % 4) Finder updates its belief (optional learning)
        pF = finder_belief_update_fn(pF, pH, depths);
        pF = ensure_prob_vec(pF, N);

        pF_hist(:,k+1)=pF; pH_hist(:,k+1)=pH;
    end

    out = struct('pF_hist',pF_hist,'pH_hist',pH_hist, ...
                 'depths_hist',depths_hist,'E_tau',Etau);
end

% ---- helpers ----
function p = ensure_prob_vec(p, N)
    p = p(:);
    assert(numel(p)==N, 'length mismatch.');
    p(p<0)=0; s=sum(p);
    if s==0, p=ones(N,1)/N; else, p=p/s; end
end
