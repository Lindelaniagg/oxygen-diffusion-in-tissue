function project = run_oxygen_project(outputRoot)
%RUN_OXYGEN_PROJECT Reproduce the numerical and ANN studies in one call.
% Save this entire file as run_oxygen_project.m, then run:
%   project = run_oxygen_project;
% No other .m files, input data or optional toolboxes are required.
% Tested with MATLAB R2026b. Figure export requires R2025a or later.
% Outputs: oxygen_project_output/results and oxygen_project_output/figures,
% beside this file. An optional outputRoot selects another destination.
% The physical model, meshes, fixed ANN split and seeds match the report.

if nargin < 1 || isempty(outputRoot)
    outputRoot = fullfile(fileparts(mfilename('fullpath')), ...
        'oxygen_project_output');
end
if isstring(outputRoot) && isscalar(outputRoot)
    outputRoot = char(outputRoot);
end
assert(ischar(outputRoot) && isrow(outputRoot), ...
    'Output folder must be a character row or a scalar string.');
assert(~verLessThan('matlab','25.1'), ...
    'This file requires MATLAB R2025a or later for figure export.');
outDir = fullfile(outputRoot,'results');
figDir = fullfile(outputRoot,'figures');
if ~exist(outDir,'dir'), mkdir(outDir); end
if ~exist(figDir,'dir'), mkdir(figDir); end
statusFile = fullfile(outDir,'reproduction_status.txt');
writeText(statusFile,'RUNNING');
startTime = tic;

fprintf('Stage 1/4: Jacobian, limiting case and convergence tests.\n');
project.checks = verify_oxygen_method(fullfile(outDir,'verification'));
assert(strcmp(project.checks.status,'ALL METHOD CHECKS PASSED'));
fprintf('Stage 2/4: physical tables, mesh and tolerance comparisons.\n');
project.report = run_sections_07_08(outDir);
assert(strcmp(project.report.status,'completed'));
fprintf('Stage 3/4: reference checks, boundary tables and six figures.\n');
project.analysis = run_sections_09_10(outDir,figDir);
assert(strcmp(project.analysis.status, ...
    'CONVERGENCE CHECKS AND MATLAB FIGURES COMPLETED'));

fprintf('Stage 4/4: dataset, three ANN fits and held-out predictions.\n');
project.ann = oxygen_ann_study(outputRoot);
assert(strcmp(project.ann.status, ...
    'ANN DATA, TRAINING, INDEPENDENT TESTS AND FIGURES COMPLETED'));
assert(project.ann.failedRuns == 0);
assert(numel(project.ann.trainingIDs) == 20);
assert(numel(project.ann.validationIDs) == 4);
assert(numel(project.ann.testIDs) == 6);

required = {'baseline_concentrations.csv','baseline_diagnostics.csv', ...
    'baseline_newton.csv','baseline_mesh_agreement.csv', ...
    'baseline_tolerance_check.csv','parameter_slices.csv', ...
    'parameter_slice_mesh_checks.csv','spatial_convergence.csv', ...
    'temporal_convergence.csv','boundary_balance_refinement.csv', ...
    'reference_and_solver_checks.csv','ann_architecture_comparison.csv', ...
    'ann_independent_tests.csv','ann_pooled_test_metrics.csv', ...
    'ann_physical_checks.csv','ann_test_predictions.csv'};
for j = 1:numel(required)
    assert(isfile(fullfile(outDir,required{j})), ...
        'Missing output: %s',required{j});
end
project.figureNames = [project.analysis.figureNames,project.ann.figureNames];
for j = 1:numel(project.figureNames)
    assert(isfile(fullfile(figDir,project.figureNames{j})), ...
        'Missing figure: %s',project.figureNames{j});
end
project.outputRoot = outputRoot;
project.elapsedSeconds = toc(startTime);
project.status = 'ALL NUMERICAL AND ANN RESULTS REPRODUCED';
save(fullfile(outDir,'complete_project_results.mat'),'project','-v7');
writeText(fullfile(outDir,'reproduction_summary.json'), ...
    jsonencode(project));
writeText(statusFile,sprintf('%s\nMATLAB %s\nElapsed %.3f s\n', ...
    project.status,version,project.elapsedSeconds));
fprintf('%s\nOutputs: %s\n',project.status,outputRoot);
end

function out = oxygen_cn(Da, kappa, N, M, opts)
%OXYGEN_CN Nonlinear Crank-Nicolson/Newton solver for Student 4.
% out = oxygen_cn(Da,kappa,N,M) integrates to dimensionless time 1.
% N spatial intervals; M time steps; c(0,t)=1; c_X(1,t)=0.
% Optional opts fields: tFinal, tol, maxNewton, maxBacktrack,
% source @(x,t), initial @(x). The source and initial callbacks are
% verification facilities; the physical model uses source=0, initial=1.
% No concentration is clipped. Failed Newton/line searches raise errors.

if nargin < 5, opts = struct(); end
validateattributes(Da, {'numeric'}, {'real','finite','scalar','nonnegative'});
validateattributes(kappa, {'numeric'}, {'real','finite','scalar','positive'});
validateattributes(N, {'numeric'}, {'real','finite','scalar','integer','>=',3});
validateattributes(M, {'numeric'}, {'real','finite','scalar','integer','positive'});
tFinal = option(opts, 'tFinal', 1);
tol = option(opts, 'tol', 1e-11);
maxNewton = option(opts, 'maxNewton', 30);
maxBacktrack = option(opts, 'maxBacktrack', 20);
source = option(opts, 'source', @(x,t) zeros(size(x)));
initial = option(opts, 'initial', @(x) ones(size(x)));
validateattributes(tFinal, {'numeric'}, {'real','finite','scalar','positive'});
validateattributes(tol, {'numeric'}, {'real','finite','scalar','positive'});
validateattributes(maxNewton, {'numeric'}, {'scalar','integer','positive'});
validateattributes(maxBacktrack, {'numeric'}, {'scalar','integer','nonnegative'});
clockStart = tic;
h = 1/N; k = tFinal/M;
x = linspace(0,1,N+1)'; t = linspace(0,tFinal,M+1);
e = ones(N,1);
Lh = spdiags([e,-2*e,e], -1:1, N, N)/(h*h);
Lh(N,N-1) = 2/(h*h); % Ghost-node elimination at the symmetry plane.
d = zeros(N,1); d(1) = 1/(h*h);
A = speye(N) - (k/2)*Lh;
B = speye(N) + (k/2)*Lh;
g = @(z) Da*z./(kappa+z);
gp = @(z) Da*kappa./(kappa+z).^2;
U = zeros(N+1,M+1);
u0 = initial(x); u0 = u0(:);
if numel(u0) ~= N+1 || any(~isfinite(u0)) || any(u0 < 0)
    error('oxygen_cn:InitialData','Initial data must be finite and nonnegative.');
end
if abs(u0(1)-1) > 1e-12
    error('oxygen_cn:InitialBoundary','Initial concentration must equal 1 at X=0.');
end
U(:,1) = u0; U(1,:) = 1;
iterations = zeros(1,M); terminalResidual = zeros(1,M);
residualHistory = cell(1,M); dampingHistory = cell(1,M);
sourceIntegral = zeros(1,M+1);
sOld = sourceValues(source,x,t(1));
sourceIntegral(1) = trapz(x,sOld);

for n = 1:M
    w = U(2:end,n);
    sNew = sourceValues(source,x,t(n+1));
    rhs = B*w + k*d - (k/2)*g(w) ...
        + (k/2)*(sOld(2:end)+sNew(2:end));
    v = w;
    F = A*v + (k/2)*g(v) - rhs;
    fn = norm(F,inf);
    rh = zeros(1,maxNewton+1); rh(1) = fn;
    ah = zeros(1,maxNewton); count = 0;
    while fn > tol && count < maxNewton
        J = A + spdiags((k/2)*gp(v),0,N,N);
        delta = J\(-F);
        alpha = 1; accepted = false;
        for backtrack = 0:maxBacktrack
            trial = v + alpha*delta;
            if all(isfinite(trial)) && all(trial >= 0)
                trialF = A*trial + (k/2)*g(trial) - rhs;
                trialNorm = norm(trialF,inf);
                if isfinite(trialNorm) && (trialNorm <= tol || ...
                        trialNorm <= (1-1e-4*alpha)*fn)
                    accepted = true;
                    break
                end
            end
            alpha = alpha/2;
        end
        if ~accepted
            error('oxygen_cn:LineSearch', ...
                'Line search failed at step %d, time %.16g, residual %.3e.', ...
                n,t(n+1),fn);
        end
        v = trial; F = trialF; fn = trialNorm;
        count = count+1; rh(count+1) = fn; ah(count) = alpha;
    end
    if ~isfinite(fn) || fn > tol
        error('oxygen_cn:NewtonLimit', ...
            'Newton failed at step %d, time %.16g, residual %.3e.', ...
            n,t(n+1),fn);
    end
    U(2:end,n+1) = v;
    iterations(n) = count; terminalResidual(n) = fn;
    residualHistory{n} = rh(1:count+1);
    dampingHistory{n} = ah(1:count);
    sourceIntegral(n+1) = trapz(x,sNew);
    sOld = sNew;
end

inventory = trapz(x,U,1);
totalConsumption = trapz(x,g(U),1);
leftFlux = (3*U(1,:)-4*U(2,:)+U(3,:))/(2*h);
neumannDerivative = (3*U(end,:)-4*U(end-1,:)+U(end-2,:))/(2*h);
[minimum,locationIndex] = min(U,[],1);
left = U(1:end-1,:); right = U(2:end,:);
belowLeft = left < 0.2; belowRight = right < 0.2;
lengths = h*double(belowLeft & belowRight);
mixed = xor(belowLeft,belowRight);
lower = min(left,right); gap = abs(right-left);
lengths(mixed) = h*(0.2-lower(mixed))./gap(mixed);
netSupply = leftFlux-totalConsumption+sourceIntegral;
balanceResidual = diff(inventory)/k ...
    - (netSupply(1:end-1)+netSupply(2:end))/2;

out = struct('x',x,'t',t,'U',U,'Da',Da,'kappa',kappa, ...
    'N',N,'M',M,'h',h,'k',k,'tol',tol,'iterations',iterations, ...
    'terminalResidual',terminalResidual,'residualHistory',{residualHistory}, ...
    'dampingHistory',{dampingHistory},'inventory',inventory, ...
    'totalConsumption',totalConsumption,'leftFlux',leftFlux, ...
    'neumannDerivative',neumannDerivative,'minimum',minimum, ...
    'minimumLocation',reshape(x(locationIndex),1,[]), ...
    'lowOxygenFraction',sum(lengths,1),'balanceResidual',balanceResidual, ...
    'sourceIntegral',sourceIntegral,'elapsedSeconds',toc(clockStart));
end

function value = option(opts,name,fallback)
if isfield(opts,name), value = opts.(name); else, value = fallback; end
end

function values = sourceValues(source,x,t)
values = source(x,t); values = values(:);
if numel(values) ~= numel(x) || any(~isfinite(values))
    error('oxygen_cn:SourceData','Source must return one finite value per node.');
end
end

function checks = verify_oxygen_method(outDir)
%VERIFY_OXYGEN_METHOD Run reproducible checks without a built-in time solver.
if ~exist(outDir,'dir'), mkdir(outDir); end
diary(fullfile(outDir,'method_checks_results.txt'));
cleanup=onCleanup(@() diary('off')); %#ok<NASGU>
format long e;
fprintf('MATLAB %s\n',version);
fprintf('Platform %s\n',computer);

% Directional difference checks include the doubled last-row coefficient.
N = 19; h = 1/N; k = 0.003; Da = 2; kappa = 0.5;
e = ones(N,1); L = spdiags([e,-2*e,e],-1:1,N,N)/(h*h);
L(N,N-1)=2/(h*h); A = speye(N)-(k/2)*L;
v = 0.4+0.2*sin((1:N)'); direction = cos((1:N)');
J = A+spdiags((k/2)*Da*kappa./(kappa+v).^2,0,N,N);
F = @(z) A*z+(k/2)*Da*z./(kappa+z);
epsilon = 1e-6;
fd = (F(v+epsilon*direction)-F(v-epsilon*direction))/(2*epsilon);
jacobianRelativeError = norm(fd-J*direction,inf)/norm(J*direction,inf);
fprintf('Jacobian directional relative error %.6e\n',jacobianRelativeError);
assert(jacobianRelativeError < 1e-8);

z = oxygen_cn(0,0.5,40,100);
zeroReactionError = max(abs(z.U(:)-1));
fprintf('Zero-consumption constant-state error %.6e\n',zeroReactionError);
assert(zeroReactionError < 1e-11);

q = pi/2; amplitude = 0.2;
exact = @(x,t) 1-amplitude*(1-exp(-t)).*sin(q*x);
source = @(x,t) -amplitude*(exp(-t)+q^2*(1-exp(-t))).*sin(q*x) ...
    + Da*exact(x,t)./(kappa+exact(x,t));
opts = struct('source',source);
Ns = [16,32,64,128]; spatialErrors = zeros(1,4);
endpointErrors = zeros(1,4); neumannChecks = zeros(1,4);
for j=1:4
    z=oxygen_cn(Da,kappa,Ns(j),4096,opts);
    spatialErrors(j)=norm(z.U(:,end)-exact(z.x,1),inf);
    endpointErrors(j)=abs(z.U(end,end)-exact(1,1));
    neumannChecks(j)=abs(z.neumannDerivative(end));
end
spatialOrders=log2(spatialErrors(1:end-1)./spatialErrors(2:end));
fprintf('MMS spatial N, maximum error, Neumann endpoint error, derivative check\n');
disp([Ns',spatialErrors',endpointErrors',neumannChecks']);
fprintf('MMS spatial orders: '); fprintf('%.6f ',spatialOrders); fprintf('\n');
assert(all(spatialOrders > 1.9 & spatialOrders < 2.1));
assert(all(diff(neumannChecks) < 0));

Ms=[16,32,64,128]; temporalErrors=zeros(1,4);
ref=oxygen_cn(Da,kappa,64,8192,opts);
for j=1:4
    z=oxygen_cn(Da,kappa,64,Ms(j),opts);
    temporalErrors(j)=norm(z.U(:,end)-ref.U(:,end),inf);
end
temporalOrders=log2(temporalErrors(1:end-1)./temporalErrors(2:end));
fprintf('MMS temporal M, same-space fine-time reference error\n');
disp([Ms',temporalErrors']);
fprintf('MMS temporal orders: '); fprintf('%.6f ',temporalOrders); fprintf('\n');
assert(all(temporalOrders > 1.85 & temporalOrders < 2.15));

pairs=[2,0.5;0.2,0.2;0.2,2;6,0.2;6,2];
physicalResults=zeros(size(pairs,1),7);
for j=1:size(pairs,1)
    z=oxygen_cn(pairs(j,1),pairs(j,2),80,1000);
    physicalResults(j,:)=[pairs(j,:),min(z.U(:)),max(z.U(:)), ...
        max(z.terminalResidual),max(z.iterations),z.lowOxygenFraction(end)];
    assert(min(z.U(:)) >= 0 && max(z.U(:)) <= 1+1e-10);
    assert(max(z.terminalResidual) <= z.tol);
    assert(all(z.lowOxygenFraction >= 0 & z.lowOxygenFraction <= 1+1e-12));
    assert(all(z.U(1,:) == 1));
end
fprintf('Physical checks: Da, kappa, min c, max c, max residual, max Newton, final low fraction\n');
disp(physicalResults);

% An excessively large step is not silently clipped or accepted.
failureIdentifier='';
try
    oxygen_cn(6,0.2,40,1);
catch problem
    failureIdentifier=problem.identifier;
end
assert(any(strcmp(failureIdentifier,{'oxygen_cn:LineSearch','oxygen_cn:NewtonLimit'})));
fprintf('Deliberately coarse-step rejection: %s\n',failureIdentifier);
checks=struct('matlabVersion',version,'platform',computer, ...
    'jacobianRelativeError',jacobianRelativeError,'zeroReactionError',zeroReactionError, ...
    'Ns',Ns,'spatialErrors',spatialErrors,'endpointErrors',endpointErrors, ...
    'neumannChecks',neumannChecks,'spatialOrders',spatialOrders, ...
    'Ms',Ms,'temporalErrors',temporalErrors,'temporalOrders',temporalOrders, ...
    'physicalResults',physicalResults,'failureIdentifier',failureIdentifier, ...
    'status','ALL METHOD CHECKS PASSED');
fid=fopen(fullfile(outDir,'verification_summary.json'),'w');
assert(fid>=0); fwrite(fid,jsonencode(checks),'char'); fclose(fid);
save(fullfile(outDir,'method_checks.mat'), ...
    'jacobianRelativeError','zeroReactionError','Ns','spatialErrors', ...
    'endpointErrors','neumannChecks','spatialOrders','Ms','temporalErrors', ...
    'temporalOrders','physicalResults','failureIdentifier');
fprintf('ALL METHOD CHECKS PASSED\n');
diary off;

end

function report = run_sections_07_08(outDir)
%RUN_SECTIONS_07_08 Reproduce the CN results and tables in Sections 7-8.
% This uses no toolbox and no built-in ODE/PDE time integrator.
if ~exist(outDir,'dir'), mkdir(outDir); end
diary(fullfile(outDir,'sections_07_08_run_log.txt'));
cleanup = onCleanup(@() diary('off')); %#ok<NASGU>
fprintf('Sections 7-8: MATLAB %s, %s\n',version,computer);
fprintf('Baseline and mesh checks started.\n');
report = struct(); report.matlabVersion=version; report.platform=computer;
base = oxygen_cn(2,0.5,160,4000);
timeCheck = oxygen_cn(2,0.5,160,8000);
spaceCheck = oxygen_cn(2,0.5,320,8000);
fine = oxygen_cn(2,0.5,640,16000);
tightCheck = oxygen_cn(2,0.5,160,4000,struct('tol',1e-13));
sampleTimes = [0.1,0.25,0.5,1]; samplePositions=[0,0.25,0.5,0.75,1];
it=round(sampleTimes/base.k)+1; ix=round(samplePositions/base.h)+1;
itT=round(sampleTimes/timeCheck.k)+1;
itS=round(sampleTimes/spaceCheck.k)+1;
itF=round(sampleTimes/fine.k)+1;
baselineDifference=abs(base.U(:,it)-fine.U(1:4:end,itF));
timeDifference=abs(base.U(:,it)-timeCheck.U(:,itT));
spaceDifference=abs(timeCheck.U(:,itT)-spaceCheck.U(1:2:end,itS));
referenceDifference=abs(spaceCheck.U(:,itS)-fine.U(1:2:end,itF));
report.mesh=struct('N',160,'M',4000,'h',base.h,'k',base.k, ...
    'referenceN',640,'referenceM',16000,'comparisonTimes',sampleTimes, ...
    'baselineVsFine',max(baselineDifference,[],1), ...
    'timeHalvingDifference',max(timeDifference,[],1), ...
    'spaceHalvingDifference',max(spaceDifference,[],1), ...
    'referenceHalvingDifference',max(referenceDifference,[],1), ...
    'nonlinearToleranceDifference',max(abs(base.U(:)-tightCheck.U(:))));
meshTable = table(sampleTimes',report.mesh.timeHalvingDifference', ...
    report.mesh.spaceHalvingDifference', ...
    report.mesh.referenceHalvingDifference',report.mesh.baselineVsFine', ...
    'VariableNames',{'tau','Dt','Dx','Dref','Dbase'});
writetable(meshTable,fullfile(outDir,'baseline_mesh_agreement.csv'));
toleranceTable = table(base.tol,tightCheck.tol, ...
    report.mesh.nonlinearToleranceDifference, ...
    'VariableNames',{'defaultTolerance','tightTolerance', ...
    'maximumTrajectoryDifference'});
writetable(toleranceTable,fullfile(outDir,'baseline_tolerance_check.csv'));
assert(max(report.mesh.baselineVsFine) < 1e-5, ...
    'Reported baseline grid fails the selected 1e-5 profile-agreement check.');
assert(min(base.U(:))>=0 && max(base.U(:))<=1+1e-10);
assert(max(base.terminalResidual)<=base.tol);
assert(all(base.lowOxygenFraction==0));
report.positions=samplePositions; report.times=sampleTimes;
report.concentrations=base.U(ix,it)';
solutionTable=array2table([sampleTimes',report.concentrations], ...
    'VariableNames',{'tau','c_X0','c_X025','c_X050','c_X075','c_X1'});
writetable(solutionTable,fullfile(outDir,'baseline_concentrations.csv'));
diagnosticTable=table(sampleTimes',base.minimum(it)', ...
    base.minimumLocation(it)',base.inventory(it)',base.totalConsumption(it)', ...
    base.leftFlux(it)',base.lowOxygenFraction(it)', ...
    'VariableNames',{'tau','cmin','Xmin','inventory','consumption','inletFlux','lowFraction'});
writetable(diagnosticTable,fullfile(outDir,'baseline_diagnostics.csv'));
report.baselineDiagnostics=table2struct(diagnosticTable);
selectedSteps=round(sampleTimes/base.k);
report.newton=struct('maxIterations',max(base.iterations), ...
    'meanIterations',mean(base.iterations), ...
    'maxTerminalResidual',max(base.terminalResidual), ...
    'minimumConcentration',min(base.U(:)),'maximumConcentration',max(base.U(:)), ...
    'minimumDamping',min([base.dampingHistory{:}]), ...
    'selectedSteps',selectedSteps,'selectedIterations',base.iterations(selectedSteps), ...
    'selectedResiduals',base.terminalResidual(selectedSteps), ...
    'firstResidualHistory',base.residualHistory{1});
newtonTable=table(selectedSteps',sampleTimes',base.iterations(selectedSteps)', ...
    base.terminalResidual(selectedSteps)', ...
    'VariableNames',{'step','tau','iterations','terminalResidual'});
writetable(newtonTable,fullfile(outDir,'baseline_newton.csv'));
report.balance=struct('finalMidpointTime',(base.t(end-1)+base.t(end))/2, ...
    'finalResidual',base.balanceResidual(end), ...
    'maxResidualAfterPointOne',max(abs(base.balanceResidual(401:end))), ...
    'finalNeumannDerivative',base.neumannDerivative(end));

% One-parameter slices plus a stronger-consumption corner case.
pairs=[0.2,0.5;2,0.5;6,0.5;2,0.2;2,2;6,0.2];
sensitivity=zeros(size(pairs,1),9);
sensitivityMesh=zeros(size(pairs,1),4);
for j=1:size(pairs,1)
    if isequal(pairs(j,:),[2,0.5])
        z=base;
        zf=spaceCheck;
    else
        z=oxygen_cn(pairs(j,1),pairs(j,2),160,4000);
        zf=oxygen_cn(pairs(j,1),pairs(j,2),320,8000);
    end
    assert(min(z.U(:))>=0 && max(z.U(:))<=1+1e-10);
    assert(max(z.terminalResidual)<=z.tol);
    assert(min(zf.U(:))>=0 && max(zf.U(:))<=1+1e-10);
    sensitivity(j,:)=[pairs(j,:),z.minimum(end),z.minimumLocation(end), ...
        z.inventory(end),z.totalConsumption(end),z.leftFlux(end), ...
        z.lowOxygenFraction(end),max(z.iterations)];
    sensitivityMesh(j,:)=[pairs(j,:), ...
        norm(z.U(:,end)-zf.U(1:2:end,end),inf), ...
        abs(z.lowOxygenFraction(end)-zf.lowOxygenFraction(end))];
end
sensitivityTable=array2table(sensitivity,'VariableNames', ...
    {'Da','kappa','cmin','Xmin','inventory','consumption','inletFlux','lowFraction','maxNewton'});
writetable(sensitivityTable,fullfile(outDir,'parameter_slices.csv'));
report.parameterSlices=table2struct(sensitivityTable);
refinementTable=array2table(sensitivityMesh,'VariableNames', ...
    {'Da','kappa','profileDifference','lowFractionDifference'});
writetable(refinementTable,fullfile(outDir,'parameter_slice_mesh_checks.csv'));
report.parameterMeshChecks=table2struct(refinementTable);
report.elapsedBaselineSeconds=base.elapsedSeconds;
report.elapsedFineSeconds=fine.elapsedSeconds;
report.status='completed';
fid=fopen(fullfile(outDir,'sections_07_08_summary.json'),'w');
assert(fid>=0); fwrite(fid,jsonencode(report),'char'); fclose(fid);
save(fullfile(outDir,'sections_07_08_results.mat'),'report','base','-v7');
fprintf('Mesh comparison, rows = baseline/fine, time, space, finer reference:\n');
fprintf('%.12e %.12e %.12e %.12e\n', ...
    [report.mesh.baselineVsFine;report.mesh.timeHalvingDifference; ...
     report.mesh.spaceHalvingDifference;report.mesh.referenceHalvingDifference]');
disp(solutionTable); disp(diagnosticTable); disp(sensitivityTable);
fprintf('Maximum accepted Newton residual %.12e\n',max(base.terminalResidual));
fprintf('SECTIONS 7-8 DATA GENERATION COMPLETED\n');
end

function analysis = run_sections_09_10(outDir,figDir)
%RUN_SECTIONS_09_10 Reproduce convergence tables and six MATLAB figures.
if ~exist(figDir,'dir'), mkdir(figDir); end
data=load(fullfile(outDir,'sections_07_08_results.mat'),'base','report');
base=data.base; report=data.report;
checks=jsondecode(fileread(fullfile(outDir,'verification','verification_summary.json')));
assert(strcmp(checks.status,'ALL METHOD CHECKS PASSED'));
analysis=struct('matlabVersion',version,'platform',computer);
Ns=checks.Ns(:); Ms=checks.Ms(:);
spatialTable=table(Ns,1./Ns,checks.spatialErrors(:), ...
    [NaN;checks.spatialOrders(:)],checks.endpointErrors(:), ...
    'VariableNames',{'Nx','h','maximumError','observedOrder','symmetryNodeError'});
temporalTable=table(Ms,1./Ms,checks.temporalErrors(:), ...
    [NaN;checks.temporalOrders(:)], ...
    'VariableNames',{'Nt','k','referenceError','observedOrder'});
writetable(spatialTable,fullfile(outDir,'spatial_convergence.csv'));
writetable(temporalTable,fullfile(outDir,'temporal_convergence.csv'));
analysis.spatial=table2struct(spatialTable);
analysis.temporal=table2struct(temporalTable);

% Check that time error/reference resolution do not mask measured errors.
Da=2; kappa=0.5; q=pi/2; a=0.2;
exact=@(x,t) 1-a*(1-exp(-t)).*sin(q*x);
source=@(x,t) -a*(exp(-t)+q^2*(1-exp(-t))).*sin(q*x) ...
    +Da*exact(x,t)./(kappa+exact(x,t));
opts=struct('source',source);
sp1=oxygen_cn(Da,kappa,128,4096,opts);
sp2=oxygen_cn(Da,kappa,128,8192,opts);
tr1=oxygen_cn(Da,kappa,64,8192,opts);
tr2=oxygen_cn(Da,kappa,64,16384,opts);
analysis.spatialTimeControl=norm(sp1.U(:,end)-sp2.U(:,end),inf);
analysis.temporalReferenceCheck=norm(tr1.U(:,end)-tr2.U(:,end),inf);
assert(analysis.spatialTimeControl < 0.01*checks.spatialErrors(end));
assert(analysis.temporalReferenceCheck < 0.01*checks.temporalErrors(end));

% Independent boundary and physical-balance refinement, with fixed k.
boundaryN=[40,80,160,320]; boundaryValues=zeros(4,4);
for j=1:4
    z=oxygen_cn(2,0.5,boundaryN(j),8000);
    assert(min(z.U(:))>=0 && max(z.U(:))<=1+1e-10);
    boundaryValues(j,:)=[boundaryN(j),z.h, ...
        abs(z.neumannDerivative(end)),abs(z.balanceResidual(end))];
end
boundaryTable=array2table(boundaryValues,'VariableNames', ...
    {'Nx','h','NeumannDerivativeMagnitude','balanceResidualMagnitude'});
boundaryTable.balanceOrder=[NaN;log2(boundaryValues(1:3,4)./boundaryValues(2:4,4))];
writetable(boundaryTable,fullfile(outDir,'boundary_balance_refinement.csv'));
analysis.boundary=table2struct(boundaryTable);

% Recompute selected profiles for the sensitivity and oxygen-availability plots.
weak=oxygen_cn(0.2,0.5,160,4000);
strong=oxygen_cn(6,0.5,160,4000);
lowK=oxygen_cn(2,0.2,160,4000);
highK=oxygen_cn(2,2,160,4000);
corner=oxygen_cn(6,0.2,160,4000);
cases={weak,strong,lowK,highK,corner};
for j=1:numel(cases)
    z=cases{j};
    assert(min(z.U(:))>=0 && max(z.U(:))<=1+1e-10);
    assert(max(z.terminalResidual)<=z.tol);
end
[~,stressStep]=max(corner.iterations);
analysis.newton=struct('baselineStep',1,'baselineHistory',base.residualHistory{1}, ...
    'stressStep',stressStep,'stressTime',corner.t(stressStep+1), ...
    'stressHistory',corner.residualHistory{stressStep}, ...
    'stressDamping',corner.dampingHistory{stressStep});
analysis.zeroConsumptionError=checks.zeroReactionError;
analysis.jacobianRelativeError=checks.jacobianRelativeError;
analysis.nonlinearToleranceDifference=report.mesh.nonlinearToleranceDifference;

checkNames = {'spatialStudyTimeHalving';'temporalReferenceHalving'; ...
    'JacobianDirectionalRelativeError';'zeroConsumptionConstantError'; ...
    'baselineToleranceTrajectoryDifference'};
checkValues = [analysis.spatialTimeControl; ...
    analysis.temporalReferenceCheck;checks.jacobianRelativeError; ...
    checks.zeroReactionError;report.mesh.nonlinearToleranceDifference];
checkTable = table(checkNames,checkValues, ...
    'VariableNames',{'check','value'});
writetable(checkTable,fullfile(outDir,'reference_and_solver_checks.csv'));

% F1: baseline concentration profiles.
f=newFigure(6.8,4.1);
times=[0,0.1,0.25,0.5,1]; it=round(times/base.k)+1;
plot(base.x,base.U(:,it),'LineWidth',1.6);
xlabel('X'); ylabel('c(X,\tau)'); grid on; xlim([0,1]); ylim([0,1.04]);
legend({'\tau = 0','\tau = 0.10','\tau = 0.25','\tau = 0.50','\tau = 1.00'}, ...
    'Location','southwest');
saveFigure(f,figDir,'baseline_profiles.png');

% F2: space-time concentration, sampled from the full baseline trajectory.
f=newFigure(6.8,4.1);
imagesc(base.x,base.t,base.U'); set(gca,'YDir','normal');
xlabel('X'); ylabel('\tau'); colormap(parula(256)); clim([0,1]);
cb=colorbar; cb.Label.String='c(X,\tau)';
saveFigure(f,figDir,'baseline_spacetime.png');

% F3: three values of each varied physical parameter.
f=newFigure(7.2,3.6); tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
nexttile; plot(base.x,[weak.U(:,end),base.U(:,end),strong.U(:,end)],'LineWidth',1.6);
xlabel('X'); ylabel('c(X,1)'); title('(a) \kappa = 0.5'); grid on; ylim([0,1.03]);
legend({'Da = 0.2','Da = 2','Da = 6'},'Location','southwest');
nexttile; plot(base.x,[lowK.U(:,end),base.U(:,end),highK.U(:,end)],'LineWidth',1.6);
xlabel('X'); ylabel('c(X,1)'); title('(b) Da = 2'); grid on; ylim([0,1.03]);
legend({'\kappa = 0.2','\kappa = 0.5','\kappa = 2'},'Location','southwest');
saveFigure(f,figDir,'parameter_sensitivity.png');

% F4: separate spatial and temporal convergence plots.
f=newFigure(7.2,3.6); tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
hs=1./Ns; ks=1./Ms; es=checks.spatialErrors(:); et=checks.temporalErrors(:);
nexttile; loglog(hs,es,'o-','LineWidth',1.5); hold on;
loglog(hs,es(end)*(hs/hs(end)).^2,'k--','LineWidth',1.1);
xlabel('h'); ylabel('E_x'); title('(a) Spatial refinement'); grid on;
xlim([min(hs)*0.8,max(hs)*1.25]); ylim([min(es)*0.7,max(es)*1.4]);
xticks(flipud(hs)); xticklabels({'1/128','1/64','1/32','1/16'});
legend({'Manufactured-solution error','C h^2'},'Location','northwest');
nexttile; loglog(ks,et,'s-','LineWidth',1.5); hold on;
loglog(ks,et(end)*(ks/ks(end)).^2,'k--','LineWidth',1.1);
xlabel('k'); ylabel('E_t'); title('(b) Temporal refinement'); grid on;
xlim([min(ks)*0.8,max(ks)*1.25]); ylim([min(et)*0.7,max(et)*1.4]);
xticks(flipud(ks)); xticklabels({'1/128','1/64','1/32','1/16'});
legend({'Same-space reference error','C k^2'},'Location','northwest');
saveFigure(f,figDir,'grid_convergence.png');

% F5: minimum oxygen and threshold-defined tissue fraction.
f=newFigure(7.2,4.0); tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
labels={'(Da,\kappa) = (2,0.5)','(Da,\kappa) = (6,0.5)','(Da,\kappa) = (6,0.2)'};
nexttile; plot(base.t,[base.minimum;strong.minimum;corner.minimum]','LineWidth',1.6);
hold on; yline(0.2,'k--','c_{crit} = 0.2','LabelHorizontalAlignment','left');
xlabel('\tau'); ylabel('c_{min}(\tau)'); title('(a) Minimum concentration'); grid on;
nexttile; plot(base.t,100*[base.lowOxygenFraction;strong.lowOxygenFraction; ...
    corner.lowOxygenFraction]','LineWidth',1.6);
xlabel('\tau'); ylabel('Tissue below threshold (%)'); title('(b) Low-oxygen fraction');
grid on; lgd=legend(labels,'Orientation','horizontal','NumColumns',3,'FontSize',8);
lgd.Layout.Tile='south';
saveFigure(f,figDir,'oxygen_availability.png');

% F6: nonlinear convergence and an independent physical-balance check.
f=newFigure(7.2,3.6); tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
r1=analysis.newton.baselineHistory; r2=analysis.newton.stressHistory;
nexttile; p1=semilogy(0:numel(r1)-1,r1,'o-','LineWidth',1.5); hold on;
p2=semilogy(0:numel(r2)-1,r2,'s-','LineWidth',1.5);
p3=yline(base.tol,'k--','LineWidth',1.1);
xlabel('Newton correction count'); ylabel('||F||_{\infty}');
title('(a) Accepted Newton steps'); grid on; xticks(0:max(numel(r1),numel(r2))-1);
xlim([-0.1,max(numel(r1),numel(r2))-0.9]);
legend([p1,p2,p3],{'Baseline, first time step','(6,0.2), selected time step','Tolerance'}, ...
    'Location','northeast','FontSize',8);
nexttile; hb=boundaryValues(:,2); eb=boundaryValues(:,4);
loglog(hb,eb,'o-','LineWidth',1.5); hold on;
loglog(hb,eb(end)*(hb/hb(end)).^2,'k--','LineWidth',1.1);
xlabel('h'); ylabel('|Balance residual|'); title('(b) Final-step balance check');
xlim([min(hb)*0.8,max(hb)*1.25]); ylim([min(eb)*0.7,max(eb)*1.4]);
xticks(flipud(hb)); xticklabels({'1/320','1/160','1/80','1/40'});
grid on; legend({'Computed residual','C h^2'},'Location','northwest');
saveFigure(f,figDir,'solver_balance_diagnostics.png');

analysis.figureNames={'baseline_profiles.png','baseline_spacetime.png', ...
    'parameter_sensitivity.png','grid_convergence.png', ...
    'oxygen_availability.png','solver_balance_diagnostics.png'};
for j=1:numel(analysis.figureNames)
    assert(isfile(fullfile(figDir,analysis.figureNames{j})));
end
analysis.status='CONVERGENCE CHECKS AND MATLAB FIGURES COMPLETED';
fid=fopen(fullfile(outDir,'sections_09_10_summary.json'),'w');
assert(fid>=0); fwrite(fid,jsonencode(analysis),'char'); fclose(fid);
save(fullfile(outDir,'sections_09_10_results.mat'),'analysis','-v7');
disp(spatialTable); disp(temporalTable); disp(boundaryTable);
fprintf('Spatial-study time-halving difference %.12e\n',analysis.spatialTimeControl);
fprintf('Temporal reference-halving difference %.12e\n',analysis.temporalReferenceCheck);
fprintf('%s\n',analysis.status);
end

function f=newFigure(width,height)
palette=[0.05,0.35,0.65;0.85,0.325,0.10;0.65,0.48,0.02; ...
    0.49,0.18,0.56;0.20,0.55,0.20;0.10,0.60,0.70;0.64,0.08,0.18];
f=figure('Visible','off','Color','w','Units','inches', ...
    'Position',[0.5,0.5,width,height], ...
    'DefaultAxesColor','w','DefaultAxesXColor','k','DefaultAxesYColor','k', ...
    'DefaultTextColor','k','DefaultAxesColorOrder',palette);
end

function saveFigure(f,folder,name)
axesHandles=findall(f,'Type','axes');
set(axesHandles,'FontName','Times New Roman','FontSize',10,'LineWidth',0.8, ...
    'Color','w','XColor','k','YColor','k','ZColor','k','GridColor',[0.65,0.65,0.65]);
set(findall(f,'Type','text'),'Color','k');
set(findall(f,'Type','legend'),'Color','w','TextColor','k','EdgeColor',[0.4,0.4,0.4]);
set(findall(f,'Type','colorbar'),'Color','k');
drawnow;
exportgraphics(f,fullfile(folder,name),'Resolution',300, ...
    'BackgroundColor','white','Padding',25);
close(f);
end

function writeText(path,text)
fid = fopen(path,'w');
assert(fid >= 0,'Cannot write output file: %s',path);
cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s',text);
end

function ann = oxygen_ann_study(outputRoot)
%OXYGEN_ANN_STUDY Generate, train and independently test the ANN surrogate.
% Base MATLAB only: analytic backpropagation and limited-memory BFGS.
% All data come from oxygen_cn, with no built-in ODE/PDE time solver.
if nargin<1
    outputRoot=fullfile(fileparts(mfilename('fullpath')),'oxygen_project_output');
end
outDir=fullfile(outputRoot,'results');
dataDir=fullfile(outputRoot,'datasets');
figDir=fullfile(outputRoot,'figures');
if ~exist(outDir,'dir'), mkdir(outDir); end
if ~exist(dataDir,'dir'), mkdir(dataDir); end
if ~exist(figDir,'dir'), mkdir(figDir); end
savedRng=rng; restoreRng=onCleanup(@() rng(savedRng)); %#ok<NASGU>
diary(fullfile(outDir,'ann_run_log.txt'));
restoreDiary=onCleanup(@() diary('off')); %#ok<NASGU>
ann=struct('matlabVersion',version,'platform',computer);

% The complete run split is fixed before generating or fitting any data.
DaValues=[0.2,1,2,3,4.5,6]; kappaValues=[0.2,0.5,1,1.5,2];
testIDs=[2,8,15,16,24,27]; validationIDs=[4,6,20,28];
trainingIDs=setdiff(1:30,[testIDs,validationIDs]);
assert(numel(trainingIDs)==20 && numel(validationIDs)==4);
assert(numel(testIDs)==6 && ismember(12,trainingIDs));
N=160; M=4000;
ix=unique([0:16,20:4:160])+1;
it=unique([round(M*linspace(0,1,41).^2),1,2,4,400,1000,2000,M])+1;
sampleX=(ix-1)'/N; sampleT=(it-1)/M;
[XX,TT]=ndgrid(sampleX,sampleT);
samplesPerRun=numel(XX);
P=zeros(4,30*samplesPerRun); target=zeros(1,size(P,2));
simulationID=zeros(1,size(P,2)); split=zeros(1,size(P,2));
runSplit=ones(30,1); runSplit(validationIDs)=2; runSplit(testIDs)=3;
inventory=zeros(30,11); failedRuns=0;
for id=1:30
    di=ceil(id/5); ki=mod(id-1,5)+1;
    Da=DaValues(di); kappa=kappaValues(ki);
    z=oxygen_cn(Da,kappa,N,M);
    fine=oxygen_cn(Da,kappa,2*N,2*M);
    assert(min(z.U(:))>=0 && max(z.U(:))<=1+1e-10);
    assert(min(fine.U(:))>=0 && max(fine.U(:))<=1+1e-10);
    assert(max(z.terminalResidual)<=z.tol);
    assert(max(fine.terminalResidual)<=fine.tol);
    values=z.U(ix,it);
    fineValues=fine.U(2*(ix-1)+1,2*(it-1)+1);
    meshDifference=max(abs(values(:)-fineValues(:)));
    finalDifference=norm(z.U(:,end)-fine.U(1:2:end,end),inf);
    cols=(id-1)*samplesPerRun+(1:samplesPerRun);
    P(:,cols)=[XX(:)';TT(:)';Da*ones(1,samplesPerRun); ...
        kappa*ones(1,samplesPerRun)];
    target(cols)=values(:)'; simulationID(cols)=id;
    split(cols)=runSplit(id);
    inventory(id,:)=[id,Da,kappa,runSplit(id),samplesPerRun, ...
        min(z.U(:)),max(z.U(:)),max(z.terminalResidual), ...
        meshDifference,finalDifference,z.elapsedSeconds];
    fprintf('Dataset run %02d/30: Da %.3g, kappa %.3g, split %d, check %.3e\n', ...
        id,Da,kappa,runSplit(id),meshDifference);
end
indexTable=array2table(inventory,'VariableNames', ...
    {'simulationID','Da','kappa','splitCode','samples','minimum','maximum', ...
    'maximumNewtonResidual','sampledMeshDifference', ...
    'finalProfileDifference','CNseconds'});
splitNames={'training','validation','test'};
indexTable.subset=reshape(splitNames(runSplit),[],1);
writetable(indexTable,fullfile(dataDir,'simulation_index.csv'));
trainMask=split==1; valMask=split==2; testMask=split==3;
assert(isempty(intersect(unique(simulationID(trainMask)), ...
    unique(simulationID(valMask)))));
assert(isempty(intersect(unique(simulationID(trainMask)), ...
    unique(simulationID(testMask)))));
assert(isempty(intersect(unique(simulationID(valMask)), ...
    unique(simulationID(testMask)))));
for j=1:3
    mask=split==j;
    sampleTable=array2table([simulationID(mask)',P(:,mask)',target(mask)'], ...
        'VariableNames',{'simulationID','X','tau','Da','kappa','c_CN'});
    writetable(sampleTable,fullfile(dataDir,[splitNames{j},'_samples.csv']));
end
save(fullfile(dataDir,'oxygen_ann_dataset.mat'),'P','target', ...
    'simulationID','split','runSplit','sampleX','sampleT','indexTable', ...
    'trainingIDs','validationIDs','testIDs','-v7');

% Only the training subset determines these normalization statistics.
scaling.inputMean=mean(P(:,trainMask),2);
scaling.inputStd=std(P(:,trainMask),0,2);
scaling.targetMean=mean(target(trainMask));
scaling.targetStd=std(target(trainMask));
assert(all(scaling.inputStd>0) && scaling.targetStd>0);
normalizationTable=table({'X';'tau';'Da';'kappa';'c_CN'}, ...
    [scaling.inputMean;scaling.targetMean], ...
    [scaling.inputStd;scaling.targetStd], ...
    'VariableNames',{'quantity','trainingMean','trainingStandardDeviation'});
writetable(normalizationTable,fullfile(dataDir,'normalization.csv'));
Ptr=(P(:,trainMask)-scaling.inputMean)./scaling.inputStd;
Pva=(P(:,valMask)-scaling.inputMean)./scaling.inputStd;
Ytr=(target(trainMask)-scaling.targetMean)/scaling.targetStd;
Yva=(target(valMask)-scaling.targetMean)/scaling.targetStd;
settings=struct('maxIterations',1800,'memory',12,'maxLineSearch',25, ...
    'armijo',1e-4,'gradientTolerance',1e-7,'validationEvery',10, ...
    'patience',250,'minimumImprovement',1e-9);
architectures={[12],[24],[24,12]}; seeds=[6412,6413,6414];
models=cell(1,3); histories=cell(1,3); trainingInfo=cell(1,3);
architectureRows=zeros(3,9);
for j=1:3
    rng(seeds(j),'twister');
    sizes=[4,architectures{j},1]; theta=annInitialize(sizes);
    if j==1
        direction=sin((1:numel(theta))'); direction=direction/norm(direction);
        [~,gradient]=annObjective(theta,sizes,Ptr(:,1:97),Ytr(1:97));
        epsilon=1e-6;
        fp=annObjective(theta+epsilon*direction,sizes,Ptr(:,1:97),Ytr(1:97));
        fm=annObjective(theta-epsilon*direction,sizes,Ptr(:,1:97),Ytr(1:97));
        fd=(fp-fm)/(2*epsilon); exact=gradient'*direction;
        ann.gradientCheck=abs(fd-exact)/max([1,abs(fd),abs(exact)]);
        assert(ann.gradientCheck<1e-7,'ANN analytic gradient check failed.');
    end
    fprintf('Training architecture %d, hidden sizes %s, seed %d.\n', ...
        j,mat2str(architectures{j}),seeds(j));
    [bestTheta,history,info]=annTrain(theta,sizes,Ptr,Ytr,Pva,Yva,settings);
    model=struct('theta',bestTheta,'sizes',sizes,'scaling',scaling, ...
        'seed',seeds(j),'architecture',architectures{j});
    models{j}=model; histories{j}=history; trainingInfo{j}=info;
    ytr=annPredict(model,P(:,trainMask)); yva=annPredict(model,P(:,valMask));
    tr=annMetrics(ytr,target(trainMask)); va=annMetrics(yva,target(valMask));
    architectureRows(j,:)=[j,numel(theta),seeds(j),info.iterations, ...
        info.bestIteration,tr.RMSE,va.RMSE,va.maximumAbsoluteError,info.seconds];
    writetable(history,fullfile(outDir,sprintf('ann_history_%d.csv',j)));
    save(fullfile(outDir,sprintf('ann_model_%d.mat',j)), ...
        'model','history','info','settings','-v7');
end
architectureTable=array2table(architectureRows,'VariableNames', ...
    {'architectureID','parameters','seed','iterations','bestIteration', ...
    'trainingRMSE','validationRMSE','validationMaximumError','trainingSeconds'});
architectureTable.hiddenSizes={'12';'24';'24-12'};
writetable(architectureTable,fullfile(outDir,'ann_architecture_comparison.csv'));
[~,selected]=min(architectureTable.validationRMSE);
bestModel=models{selected};
fprintf('Selected architecture %d using validation RMSE only.\n',selected);

% Test predictions are first evaluated after architecture selection.
testPrediction=annPredict(bestModel,P(:,testMask));
testTarget=target(testMask); testP=P(:,testMask);
testSimulationID=simulationID(testMask);
aggregate=annMetrics(testPrediction,testTarget);
aggregateTable=struct2table(aggregate);
aggregateTable.samples=numel(testTarget);
writetable(aggregateTable,fullfile(outDir,'ann_pooled_test_metrics.csv'));
independentRows=zeros(6,14); testPredictions=cell(1,6);
for j=1:6
    id=testIDs(j); mask=testSimulationID==id;
    inputs=testP(:,mask); truth=testTarget(mask);
    prediction=testPrediction(mask); testPredictions{j}=prediction;
    m=annMetrics(prediction,truth);
    annPredict(bestModel,inputs); % Warm-up, excluded from timing.
    elapsed=zeros(1,7);
    for repeat=1:7
        timer=tic; unused=annPredict(bestModel,inputs); %#ok<NASGU>
        elapsed(repeat)=toc(timer);
    end
    seconds=median(elapsed);
    independentRows(j,:)=[id,inventory(id,2:3),numel(truth), ...
        m.MAE,m.RMSE,m.maximumAbsoluteError,m.R2, ...
        min(prediction),max(prediction),sum(prediction<0), ...
        sum(prediction>1),inventory(id,11),seconds];
end
testTable=array2table(independentRows,'VariableNames', ...
    {'simulationID','Da','kappa','samples','MAE','RMSE','maximumAbsoluteError', ...
    'R2','minimumPrediction','maximumPrediction','negativeCount', ...
    'aboveOneCount','CNseconds','ANNseconds'});
testTable.querySpeedRatio=testTable.CNseconds./testTable.ANNseconds;
writetable(testTable,fullfile(outDir,'ann_independent_tests.csv'));
predictionTable=array2table([testSimulationID',testP',testTarget', ...
    testPrediction',(testPrediction-testTarget)'], ...
    'VariableNames',{'simulationID','X','tau','Da','kappa','c_CN','c_ANN','residual'});
writetable(predictionTable,fullfile(outDir,'ann_test_predictions.csv'));

% Evaluate boundary/initial behaviour on all six held-out simulations.
physicalRows=zeros(6,9);
for j=1:6
    id=testIDs(j); Da=inventory(id,2); kappa=inventory(id,3);
    initialInputs=[sampleX';zeros(1,numel(sampleX)); ...
        Da*ones(1,numel(sampleX));kappa*ones(1,numel(sampleX))];
    leftInputs=[zeros(1,numel(sampleT));sampleT; ...
        Da*ones(size(sampleT));kappa*ones(size(sampleT))];
    initialError=max(abs(annPredict(bestModel,initialInputs)-1));
    leftError=max(abs(annPredict(bestModel,leftInputs)-1));
    delta=1/160;
    rightInputs=[ones(1,numel(sampleT));sampleT; ...
        Da*ones(size(sampleT));kappa*ones(size(sampleT))];
    middleInputs=rightInputs; middleInputs(1,:)=1-delta;
    innerInputs=rightInputs; innerInputs(1,:)=1-2*delta;
    derivative=(3*annPredict(bestModel,rightInputs) ...
        -4*annPredict(bestModel,middleInputs)+annPredict(bestModel,innerInputs))/(2*delta);
    physicalRows(j,:)=[id,Da,kappa,initialError,leftError, ...
        max(abs(derivative)),testTable.minimumPrediction(j), ...
        testTable.maximumPrediction(j), ...
        testTable.negativeCount(j)+testTable.aboveOneCount(j)];
end
physicalTable=array2table(physicalRows,'VariableNames', ...
    {'simulationID','Da','kappa','initialMaximumError','leftMaximumError', ...
    'rightDerivativeMaximum','minimumPrediction','maximumPrediction','outsideCount'});
writetable(physicalTable,fullfile(outDir,'ann_physical_checks.csv'));

ann.inventory=table2struct(indexTable);
ann.samplesPerSimulation=samplesPerRun;
ann.spatialSamples=numel(sampleX); ann.temporalSamples=numel(sampleT);
ann.trainingSamples=sum(trainMask); ann.validationSamples=sum(valMask);
ann.testSamples=sum(testMask); ann.trainingIDs=trainingIDs;
ann.validationIDs=validationIDs; ann.testIDs=testIDs;
ann.failedRuns=failedRuns;
ann.maximumSampledMeshDifference=max(inventory(:,9));
ann.maximumFinalProfileDifference=max(inventory(:,10));
ann.scaling=scaling; ann.settings=settings;
ann.architectures=table2struct(architectureTable);
ann.trainingInfo=trainingInfo;
ann.selectedArchitecture=selected; ann.testMetrics=aggregate;
ann.independentTests=table2struct(testTable);
ann.physicalChecks=table2struct(physicalTable);
ann.relativeError='No pointwise relative error is reported near zero.';

% F5: CN and ANN on two complete held-out parameter combinations.
f=annFigure(7.2,4.6); tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
showIDs=[testIDs(1),testIDs(end)]; showTimes=[0.1,0.25,0.5,1];
for panel=1:2
    id=showIDs(panel); z=oxygen_cn(inventory(id,2),inventory(id,3),N,M);
    nexttile; hold on; colors=lines(4); handles=gobjects(1,8); labels=cell(1,8);
    for q=1:4
        inputs=[z.x';showTimes(q)*ones(1,N+1); ...
            z.Da*ones(1,N+1);z.kappa*ones(1,N+1)];
        a=plot(z.x,z.U(:,round(showTimes(q)*M)+1), ...
            '-','Color',colors(q,:),'LineWidth',1.3);
        b=plot(z.x,annPredict(bestModel,inputs),'--', ...
            'Color',colors(q,:),'LineWidth',1.3);
        handles(2*q-1)=a; handles(2*q)=b;
        labels{2*q-1}=sprintf('CN, \\tau = %.2f',showTimes(q));
        labels{2*q}=sprintf('ANN, \\tau = %.2f',showTimes(q));
    end
    xlabel('X'); ylabel('c'); grid on;
    title(sprintf('Da = %.1f, \\kappa = %.1f',z.Da,z.kappa));
end
lgd=legend(handles,labels,'NumColumns',4,'FontSize',7.5);
lgd.Layout.Tile='south';
annSaveFigure(f,figDir,'ann_unseen_profiles.png');

% F6: error map on the strongest selected held-out case, all solver nodes.
id=testIDs(end); z=oxygen_cn(inventory(id,2),inventory(id,3),N,M);
[XF,TF]=ndgrid(z.x,z.t);
fullInputs=[XF(:)';TF(:)';z.Da*ones(1,numel(XF));z.kappa*ones(1,numel(XF))];
fullPrediction=reshape(annPredict(bestModel,fullInputs),size(z.U));
fullError=abs(fullPrediction-z.U);
ann.errorMap=struct('simulationID',id,'Da',z.Da,'kappa',z.kappa, ...
    'maximumAbsoluteError',max(fullError(:)), ...
    'RMSE',sqrt(mean(fullError(:).^2)), ...
    'minimumPrediction',min(fullPrediction(:)), ...
    'maximumPrediction',max(fullPrediction(:)), ...
    'negativeCount',sum(fullPrediction(:)<0), ...
    'aboveOneCount',sum(fullPrediction(:)>1));
f=annFigure(6.8,4.1);
imagesc(z.x,z.t,fullError'); set(gca,'YDir','normal');
xlabel('X'); ylabel('\tau'); colormap(parula(256));
cb=colorbar; cb.Label.String='|c_{ANN}-c_{CN}|';
annSaveFigure(f,figDir,'ann_error_map.png');

% F7: held-out prediction scatter, recorded histories and residuals.
f=annFigure(5.8,4.2); scatter(testTarget,testPrediction,5,'filled'); hold on;
plot([0,1],[0,1],'k--','LineWidth',1.2);
xlabel('CN concentration'); ylabel('ANN concentration'); grid on; axis equal;
annSaveFigure(f,figDir,'ann_test_scatter.png');
f=annFigure(7.2,3.7); tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
nexttile; hold on;
for j=1:3
    h=histories{j}; semilogy(h.iteration, ...
        sqrt(h.validationMSE)*scaling.targetStd,'LineWidth',1.3);
end
xlabel('L-BFGS iteration'); ylabel('Validation RMSE'); grid on;
set(gca,'YScale','log');
legend({'12','24','24-12'},'Location','northeast'); title('(a) Architecture comparison');
nexttile; h=histories{selected};
semilogy(h.iteration,sqrt(h.trainingMSE)*scaling.targetStd,'-', ...
    h.iteration,sqrt(h.validationMSE)*scaling.targetStd,'--','LineWidth',1.3);
xlabel('L-BFGS iteration'); ylabel('RMSE'); grid on;
legend({'Training','Validation'},'Location','northeast'); title('(b) Selected architecture');
annSaveFigure(f,figDir,'ann_training_history.png');
f=annFigure(6.0,4.1);
histogram(testPrediction-testTarget,60,'Normalization','probability');
xlabel('c_{ANN}-c_{CN}'); ylabel('Sample fraction'); grid on;
annSaveFigure(f,figDir,'ann_test_residuals.png');
ann.figureNames={'ann_unseen_profiles.png','ann_error_map.png', ...
    'ann_test_scatter.png','ann_training_history.png','ann_test_residuals.png'};
ann.status='ANN DATA, TRAINING, INDEPENDENT TESTS AND FIGURES COMPLETED';
save(fullfile(outDir,'ann_results.mat'),'ann','models','histories', ...
    'bestModel','architectureTable','testTable','physicalTable','-v7');
fid=fopen(fullfile(outDir,'ann_summary.json'),'w'); assert(fid>=0);
fwrite(fid,jsonencode(ann),'char'); fclose(fid);
fprintf('Independent test MAE %.8g, RMSE %.8g, max %.8g, R2 %.8g\n', ...
    aggregate.MAE,aggregate.RMSE,aggregate.maximumAbsoluteError,aggregate.R2);
fprintf('%s\n',ann.status);
end

function theta=annInitialize(sizes)
theta=[];
for j=1:numel(sizes)-1
    bound=sqrt(6/(sizes(j)+sizes(j+1)));
    W=(2*rand(sizes(j+1),sizes(j))-1)*bound;
    theta=[theta;W(:);zeros(sizes(j+1),1)]; %#ok<AGROW>
end
end

function [prediction,activation,weights]=annForward(theta,sizes,X)
layers=numel(sizes)-1; activation=cell(1,layers+1); weights=cell(1,layers);
activation{1}=X; offset=0;
for j=1:layers
    count=sizes(j+1)*sizes(j);
    weights{j}=reshape(theta(offset+(1:count)),sizes(j+1),sizes(j));
    offset=offset+count; b=theta(offset+(1:sizes(j+1)));
    offset=offset+sizes(j+1);
    Z=weights{j}*activation{j}+b;
    if j<layers, activation{j+1}=tanh(Z); else, activation{j+1}=Z; end
end
prediction=activation{end};
end

function [loss,gradient]=annObjective(theta,sizes,X,Y)
[prediction,activation,W]=annForward(theta,sizes,X);
residual=prediction-Y; loss=mean(residual.^2);
if nargout<2, return; end
layers=numel(sizes)-1; pieces=cell(1,2*layers);
D=(2/numel(Y))*residual;
for j=layers:-1:1
    gW=D*activation{j}'; gb=sum(D,2);
    pieces{2*j-1}=gW(:); pieces{2*j}=gb(:);
    if j>1, D=(W{j}'*D).*(1-activation{j}.^2); end
end
gradient=vertcat(pieces{:});
end

function [bestTheta,history,info]=annTrain(theta,sizes,X,Y,Xv,Yv,settings)
timer=tic; [loss,g]=annObjective(theta,sizes,X,Y);
validation=annObjective(theta,sizes,Xv,Yv);
bestTheta=theta; bestValidation=validation; bestIteration=0;
lastImprovement=0; S=[]; Z=[];
records=[0,loss,validation,norm(g,inf),0];
reason='maximum iterations'; iteration=0;
for iteration=1:settings.maxIterations
    if norm(g,inf)<settings.gradientTolerance
        reason='gradient tolerance'; iteration=iteration-1; break
    end
    q=g; alpha=zeros(1,size(S,2)); rho=alpha;
    for j=size(S,2):-1:1
        rho(j)=1/(Z(:,j)'*S(:,j)); alpha(j)=rho(j)*(S(:,j)'*q);
        q=q-alpha(j)*Z(:,j);
    end
    if isempty(S), gamma=1; else
        gamma=(S(:,end)'*Z(:,end))/(Z(:,end)'*Z(:,end));
    end
    direction=max(1e-8,min(gamma,1e3))*q;
    for j=1:size(S,2)
        beta=rho(j)*(Z(:,j)'*direction);
        direction=direction+S(:,j)*(alpha(j)-beta);
    end
    direction=-direction;
    if g'*direction>=0, direction=-g; S=[]; Z=[]; end
    step=1; accepted=false;
    for search=1:settings.maxLineSearch
        candidate=theta+step*direction;
        candidateLoss=annObjective(candidate,sizes,X,Y);
        if isfinite(candidateLoss) && ...
                candidateLoss<=loss+settings.armijo*step*(g'*direction)
            accepted=true; break
        end
        step=step/2;
    end
    if ~accepted, reason='line search limit'; iteration=iteration-1; break; end
    [newLoss,newGradient]=annObjective(candidate,sizes,X,Y);
    s=candidate-theta; z=newGradient-g;
    if s'*z>1e-12*norm(s)*norm(z)
        S=[S,s]; Z=[Z,z]; %#ok<AGROW>
        if size(S,2)>settings.memory, S=S(:,2:end); Z=Z(:,2:end); end
    end
    theta=candidate; loss=newLoss; g=newGradient;
    if mod(iteration,settings.validationEvery)==0 || iteration==settings.maxIterations
        validation=annObjective(theta,sizes,Xv,Yv);
        records(end+1,:)=[iteration,loss,validation,norm(g,inf),step]; %#ok<AGROW>
        if validation<bestValidation
            if bestValidation-validation>settings.minimumImprovement
                lastImprovement=iteration;
            end
            bestValidation=validation; bestTheta=theta; bestIteration=iteration;
        end
        if mod(iteration,100)==0
            fprintf('  iteration %d, training MSE %.6e, validation MSE %.6e\n', ...
                iteration,loss,validation);
        end
        if iteration-lastImprovement>=settings.patience
            reason='validation patience'; break
        end
    end
end
history=array2table(records,'VariableNames', ...
    {'iteration','trainingMSE','validationMSE','gradientInfinityNorm','stepLength'});
info=struct('iterations',iteration,'bestIteration',bestIteration, ...
    'bestValidationMSE',bestValidation,'stopReason',reason,'seconds',toc(timer));
end

function prediction=annPredict(model,P)
X=(P-model.scaling.inputMean)./model.scaling.inputStd;
prediction=annForward(model.theta,model.sizes,X)*model.scaling.targetStd ...
    +model.scaling.targetMean;
end

function metrics=annMetrics(prediction,target)
residual=prediction-target; denominator=sum((target-mean(target)).^2);
R2=NaN;
if denominator>0, R2=1-sum(residual.^2)/denominator; end
metrics=struct('MAE',mean(abs(residual)),'RMSE',sqrt(mean(residual.^2)), ...
    'maximumAbsoluteError',max(abs(residual)),'R2',R2);
end

function f=annFigure(width,height)
palette=[0.05,0.35,0.65;0.85,0.325,0.10;0.65,0.48,0.02; ...
    0.49,0.18,0.56;0.20,0.55,0.20];
f=figure('Visible','off','Color','w','Units','inches', ...
    'Position',[0.5,0.5,width,height],'DefaultAxesColor','w', ...
    'DefaultAxesXColor','k','DefaultAxesYColor','k','DefaultTextColor','k', ...
    'DefaultAxesColorOrder',palette);
end

function annSaveFigure(f,folder,name)
set(findall(f,'Type','axes'),'FontName','Times New Roman','FontSize',10, ...
    'Color','w','XColor','k','YColor','k');
set(findall(f,'Type','text'),'Color','k');
set(findall(f,'Type','legend'),'Color','w','TextColor','k');
set(findall(f,'Type','colorbar'),'Color','k');
drawnow; exportgraphics(f,fullfile(folder,name),'Resolution',300, ...
    'BackgroundColor','white','Padding',25); close(f);
end
