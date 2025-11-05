function depths = finder_depths_greedy(pF, N)
% depths(s): posterior balancing로 s를 찾는 데 걸리는 질의 수
    if nargin < 2, N = numel(pF); end
    pF = pF(:);
    assert(numel(pF)==N, 'pF length mismatch.');
    if sum(pF)<=0, pF = ones(N,1)/N; else, pF = pF/sum(pF); end

    depths = zeros(N,1);
    for s = 1:N
        A  = (1:N)';                 % feasible set
        pA = renorm_on_A(pF, A);     % belief posterior on A
        t = 0;
        while true
            q = choose_query_greedy(pA, A);  % balance posterior mass
            t = t + 1;
            if s==q
                depths(s)=t; break;
            elseif s>q
                A = A(A>q);
            else
                A = A(A<q);
            end
            if isempty(A), depths(s)=t; break; end
            pA = renorm_on_A(pF, A);
            if sum(pA)==0 || any(isnan(pA)), pA = ones(numel(A),1)/numel(A); end
        end
    end
end

% ---- helpers ----
function pA = renorm_on_A(p, A)
    pA = p(A); s = sum(pA); if s>0, pA = pA/s; end
end

function q = choose_query_greedy(pA, A)
    cdfA = cumsum(pA);
    [~,idx] = min(abs(cdfA - 0.5));
    q = A(idx);
end
