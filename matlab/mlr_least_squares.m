% mlr_least_squares.m
% Assignment 01 - IS-385 Numerical Methods (UNSCH)
% Multiple Linear Regression by least squares in base MATLAB (no toolbox).
%
% Solves the normal equations system (X'X)a = X'y using MATLAB's backslash
% operator (\), which applies a numerically stable QR factorization
% (course topic: solving linear systems).
% Serves as a cross-check of the result obtained in Python.

clc;
fprintf('=== MLR by least squares - Computer Activity (DELVE) ===\n\n');

% --- 1. Load data ----------------------------------------------------------
baseDir = fileparts(mfilename('fullpath'));
csvPath = fullfile(baseDir, '..', 'data', 'cpu_act.csv');
T = readtable(csvPath);
fprintf('Data: %d observations x %d columns\n', height(T), width(T));

names = T.Properties.VariableNames;
X = T{:, 1:21};       % 21 predictors (lread ... freeswap)
y = T.usr;            % target: %% CPU time in user mode
n = size(X, 1);

% --- 2. Least-squares fit: a = X \ y ----------------------------------------
Xa = [ones(n,1) X];               % column of ones for the intercept a0
a  = Xa \ y;                      % least squares via QR (base MATLAB)

% Equivalent using explicit normal equations (course form):
aNormal = (Xa' * Xa) \ (Xa' * y);
diffInternal = max(abs(a - aNormal));
fprintf('Max diff backslash vs normal equations: %.3e\n', diffInternal);

% System condition number (course topic: conditioning, kappa(A))
kappa = cond(Xa' * Xa);
fprintf('Condition number cond(X''X) = %.4e\n', kappa);

% --- 3. Overall fit metrics --------------------------------------------------
yHat = Xa * a;
Sr = sum((y - yHat).^2);          % residual sum of squares
St = sum((y - mean(y)).^2);       % total sum of squares
R2 = (St - Sr) / St;              % coefficient of determination (Chapra)
Syx = sqrt(Sr / (n - 22));        % standard error of the estimate (22 parameters)
fprintf('\nR2 (overall fit)            = %.6f\n', R2);
fprintf('Standard error of estimate  = %.4f\n', Syx);
fprintf('Intercept a0                = %.6f\n', a(1));

% --- 4. Export coefficients for comparison with Python ----------------------
labels = [{'intercept'}, names(1:21)]';
Tout = table(labels, a, 'VariableNames', {'variable', 'coef_matlab'});
writetable(Tout, fullfile(baseDir, 'coef_mlr_matlab.csv'));
fprintf('\nCoefficients exported to coef_mlr_matlab.csv\n');
fprintf('=== END ===\n');
