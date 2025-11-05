% PARAMETERS
N  = 11;
K  = 100;
pF0 = ones(N,1)/N;              % Finder belief: uniform
pH0 = 0.9*one_hot(7,N) + 0.1*ones(N,1)/N;  % Hider truth: p focused around 73.
pH0 = pH0 ./ sum(pH0);

% Hooks
tauH = 1.5;
hider_hook1   = @(depths,pH_prev) hider_softmax_br(depths,pH_prev,tauH);
hider_hook2  = @hider_fixed_hook;
finder_hook1 = @(pF_prev,pH_prev,depths) finder_belief_static(pF_prev,pH_prev,depths);
finder_hook2 = @(pF_prev,pH_prev,depths) finder_belief_relax(pF_prev,pH_prev,depths,0.2);
finder_hook3  = @(pF_prev,pH_prev,depths) finder_belief_dirichlet(pF_prev,pH_prev,depths,0.2,1e-3);

% (A) Finder belief fixed
clear finder_belief_dirichlet  % ← persistent counts initialize
out1 = alternating_update_mismatch(pF0, pH0, K, N, hider_hook1, finder_hook1);

% (B) Finder belief gradient descent
clear finder_belief_dirichlet  % ← persistent counts initialize
out2 = alternating_update_mismatch(pF0, pH0, K, N, hider_hook1, finder_hook3);

% (C) Hider fixed.
clear finder_belief_dirichlet  % ← persistent counts initialize
out3 = alternating_update_mismatch(pF0, pH0, K, N, hider_hook2, finder_hook3);

% expected question length
% disp(out1.E_tau), disp(out2.E_tau);

%% Plot
figure(1); clf
plot(1:N, out1.pF_hist(:,end)); hold on
plot(1:N, out1.pH_hist(:,end));
grid on; title("Finder fixed (Hider soft-BR)"); xlabel("N"); ylabel("p");
legend(["Finder","Hider"]);

figure(2); clf
plot(1:N, out2.pF_hist(:,end)); hold on
plot(1:N, out2.pH_hist(:,end));
grid on; title("Both update (Dirichlet belief + Hider soft-BR)");
xlabel("N"); ylabel("p"); legend(["Finder","Hider"]);

figure(3); clf
plot(1:N, out3.pF_hist(:,end)); hold on
plot(1:N, out3.pH_hist(:,end),'--');
grid on; title("Hider fixed (Finder Dirichlet belief)");
xlabel("N"); ylabel("p"); legend(["Finder","Hider"]);


%% Helper: one-hot
% function v = one_hot(idx, N)
%     v = zeros(N,1); v(idx)=1;
% end

%% ===== Information-theoretic metrics =====
% bits entropy gain, efficiency (= bits per expected query)

metrics1 = analyze_info_metrics(out1);
metrics2 = analyze_info_metrics(out2);
metrics3 = analyze_info_metrics(out3);

disp('--- Summary (H_F: Finder belief entropy, in bits) ---');
fprintf('out1: H_F(0)=%.3f -> H_F(K)=%.3f,  Sum(I)=%.3f bits\n', ...
    metrics1.HF(1), metrics1.HF(end), sum(metrics1.I));
fprintf('out2: H_F(0)=%.3f -> H_F(K)=%.3f,  Sum(I)=%.3f bits\n', ...
    metrics2.HF(1), metrics2.HF(end), sum(metrics2.I));
fprintf('out3: H_F(0)=%.3f -> H_F(K)=%.3f,  Sum(I)=%.3f bits\n', ...
    metrics3.HF(1), metrics3.HF(end), sum(metrics3.I));

figure(4); clf
t = 0:K;
subplot(3,1,1);
plot(t, metrics1.HF,'-','DisplayName','H_F (Finder)'); hold on
plot(t, metrics1.HH,'--','DisplayName','H_H (Hider)');
title('out1: Entropies over iterations'); xlabel('Iteration'); ylabel('bits'); grid on; legend

subplot(3,1,2);
plot(1:K, metrics1.I,'-o'); title('out1: Information gain per iteration');
xlabel('Iteration'); ylabel('bits'); grid on

subplot(3,1,3);
plot(1:K, metrics1.eff,'-o'); title('out1: Efficiency = I / E[\tau]');
xlabel('Iteration'); ylabel('bits per expected query'); grid on

figure(5); clf
t = 0:K;
subplot(3,1,1);
plot(t, metrics2.HF,'-','DisplayName','H_F (Finder)'); hold on
plot(t, metrics2.HH,'--','DisplayName','H_H (Hider)');
title('out2: Entropies over iterations'); xlabel('Iteration'); ylabel('bits'); grid on; legend

subplot(3,1,2);
plot(1:K, metrics2.I,'-o'); title('out2: Information gain per iteration');
xlabel('Iteration'); ylabel('bits'); grid on

subplot(3,1,3);
plot(1:K, metrics2.eff,'-o'); title('out2: Efficiency = I / E[\tau]');
xlabel('Iteration'); ylabel('bits per expected query'); grid on

figure(6); clf
t = 0:K;
subplot(3,1,1);
plot(t, metrics3.HF,'-','DisplayName','H_F (Finder)'); hold on
plot(t, metrics3.HH,'--','DisplayName','H_H (Hider)');
title('out3: Entropies over iterations'); xlabel('Iteration'); ylabel('bits'); grid on; legend

subplot(3,1,2);
plot(1:K, metrics3.I,'-o'); title('out3: Information gain per iteration');
xlabel('Iteration'); ylabel('bits'); grid on

subplot(3,1,3);
plot(1:K, metrics3.eff,'-o'); title('out3: Efficiency = I / E[\tau]');
xlabel('Iteration'); ylabel('bits per expected query'); grid on


%% ===== Helpers =====
function M = analyze_info_metrics(out)
    pF = out.pF_hist;  % N x (K+1)
    pH = out.pH_hist;
    E  = out.E_tau(:); % K x 1
    K  = size(pF,2) - 1;

    HF = zeros(K+1,1); HH = zeros(K+1,1);
    for k = 1:K+1
        HF(k) = entropy_bits(pF(:,k));
        HH(k) = entropy_bits(pH(:,k));
    end
    I = HF(1:K) - HF(2:K+1);        % per-iteration info gain (bits)
    eff = I ./ max(E, eps);         % bits per expected query

    M = struct('HF',HF,'HH',HH,'I',I,'eff',eff,'E',E);
end

function H = entropy_bits(p)
% Shannon entropy in bits
    p = p(:) / max(sum(p), eps);
    p = max(p, 0); 
    p = p / max(sum(p), eps);
    H = -sum( p .* log2(p + 1e-12) );
end
