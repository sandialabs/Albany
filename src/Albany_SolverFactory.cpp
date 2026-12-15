//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_SolverFactory.hpp"
#include "Albany_PiroObserver.hpp"
#include "Albany_PiroTempusObserver.hpp"
#include "Albany_ModelEvaluator.hpp"
#include "Albany_ExplicitODEModelEvaluator.hpp"
#include "Albany_ConsistentInitialStateSolver.hpp"
#include "Albany_AbstractProblem.hpp"
#include "Albany_Application.hpp"
#include "Albany_Utils.hpp"
#include "Albany_ThyraUtils.hpp"
#include "Albany_Macros.hpp"
#include "Albany_StringUtils.hpp"
#include "Albany_DOFManager.hpp"

#include "Piro_ProviderBase.hpp"
#include "Piro_NOXSolver.hpp"
#include "Piro_SolverFactory.hpp"
#include "Piro_StratimikosUtils.hpp"
#include "Piro_ProductModelEval.hpp"
#include "Piro_TempusSolver.hpp"

#include "Stratimikos_DefaultLinearSolverBuilder.hpp"

#ifdef ALBANY_IFPACK2
#include "Teuchos_AbstractFactoryStd.hpp"
#include "Thyra_Ifpack2PreconditionerFactory.hpp"
#endif /* ALBANY_IFPACK2 */

#ifdef ALBANY_MUELU
#include "Stratimikos_MueLuHelpers.hpp"
#endif /* ALBANY_MUELU */

#ifdef ALBANY_FROSCH
#include "Stratimikos_FROSch_def.hpp"
#endif /* ALBANY_FROSCH */

#ifdef ALBANY_TEKO
#include "Teko_StratimikosFactory.hpp"
#endif

#include "Thyra_DefaultModelEvaluatorWithSolveFactory.hpp"
#include "Thyra_DetachedVectorView.hpp"
#include "Thyra_VectorStdOps.hpp"

#include "Teuchos_TestForException.hpp"
#include "Teuchos_XMLParameterListHelpers.hpp"
#include "Teuchos_YamlParameterListHelpers.hpp"

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

namespace {

void
enableMueLu(
    Stratimikos::DefaultLinearSolverBuilder&    linearSolverBuilder)
{
#ifdef ALBANY_MUELU
  Stratimikos::enableMueLu<ST, LO, Tpetra_GO, KokkosNode>(linearSolverBuilder);
#endif
}

void
enableFROSch(Stratimikos::DefaultLinearSolverBuilder&    linearSolverBuilder)
{
#ifdef ALBANY_FROSCH
    Stratimikos::enableFROSch<LO,Tpetra_GO, KokkosNode>(linearSolverBuilder);
#else
  (void) linearSolverBuilder;
#endif
}

Teuchos::RCP<Thyra_LOWS_Factory>
buildLinearSolveStrategy(const Teuchos::RCP<Teuchos::ParameterList>& stratParams)
{
  const auto linearSolverBuilder = Teuchos::rcp(new Stratimikos::DefaultLinearSolverBuilder);
  enableMueLu(*linearSolverBuilder);
  enableFROSch(*linearSolverBuilder);
#ifdef ALBANY_TEKO
  Teko::addTekoToStratimikosBuilder(*linearSolverBuilder, "Teko");
#endif
  linearSolverBuilder->setParameterList(stratParams);
  return createLinearSolveStrategy(*linearSolverBuilder);
}

// Value of a parameter of a const list, or a default if the parameter is not set
template<typename T>
T getOr (const Teuchos::ParameterList& pl, const std::string& name, const T& defaultValue)
{
  return pl.isType<T>(name) ? pl.get<T>(name) : defaultValue;
}

// Whether the transient sensitivities are computed by the adjoint sensitivity integrator of
// Tempus: Tempus-driven transient optimization (analysis), or adjoint sensitivities of a
// transient solve (forward mode). The ROL-driven transient optimization (ROL dynamic
// constraints) uses discrete adjoints instead, which need the actual mass matrix.
bool usesTempusAdjointIntegrator (const Teuchos::ParameterList& piroParams,
                                  const Teuchos::ParameterList& problemParams,
                                  const bool forwardMode)
{
  if (getOr<std::string>(problemParams,"Solution Method","Steady") != "Transient") {
    return false;
  }
  if (forwardMode) {
    return getOr<std::string>(piroParams,"Sensitivity Method","None") == "Adjoint" &&
           getOr<bool>(problemParams,"Compute Sensitivities",false);
  }
  if (!piroParams.isSublist("Analysis")) {
    return false;
  }
  const auto& analysisParams = piroParams.sublist("Analysis");
  return getOr<bool>(analysisParams,"Transient",false) &&
         getOr<std::string>(analysisParams,"Analysis Package","") == "ROL" &&
         analysisParams.isSublist("ROL") &&
         getOr<bool>(analysisParams.sublist("ROL"),"Tempus Driver",false);
}

// Whether Problem->Dirichlet BCs has weak Dirichlet conditions ("DBC on NS ...", also time
// dependent or prescribing a field), as opposed to strong ones ("SDBC on NS ...")
bool hasWeakDirichletBCs (const Teuchos::ParameterList& problemParams)
{
  if (!problemParams.isSublist("Dirichlet BCs")) {
    return false;
  }
  const auto& dbcParams = problemParams.sublist("Dirichlet BCs");
  for (auto it=dbcParams.begin(); it!=dbcParams.end(); ++it) {
    const std::string& name = dbcParams.name(it);
    if (name.find("DBC on NS ")!=std::string::npos && name.find("SDBC on NS ")==std::string::npos) {
      return true;
    }
  }
  return false;
}

// The "NOX" list of the nonlinear solver of the Tempus stepper (Piro->Tempus list), or null
// if the stepper has no solver list of its own (e.g., Tempus default solver)
const Teuchos::ParameterList*
getTempusStepperNOXParams (const Teuchos::ParameterList& tempusParams)
{
  const auto integratorName = getOr<std::string>(tempusParams,"Integrator Name","");
  if (integratorName.empty() || !tempusParams.isSublist(integratorName)) {
    return nullptr;
  }
  const auto stepperName = getOr<std::string>(tempusParams.sublist(integratorName),"Stepper Name","");
  if (stepperName.empty() || !tempusParams.isSublist(stepperName)) {
    return nullptr;
  }
  const auto& stepperParams = tempusParams.sublist(stepperName);
  const auto solverName = getOr<std::string>(stepperParams,"Solver Name","");
  if (solverName.empty() || !stepperParams.isSublist(solverName) ||
      !stepperParams.sublist(solverName).isSublist("NOX")) {
    return nullptr;
  }
  return &stepperParams.sublist(solverName).sublist("NOX");
}

// The Stratimikos list of a NOX list (Direction->Newton->Stratimikos Linear Solver->Stratimikos),
// or null if there is none
const Teuchos::ParameterList*
getNOXStratimikosParams (const Teuchos::ParameterList& noxParams)
{
  if (noxParams.isSublist("Direction") &&
      noxParams.sublist("Direction").isSublist("Newton") &&
      noxParams.sublist("Direction").sublist("Newton").isSublist("Stratimikos Linear Solver") &&
      noxParams.sublist("Direction").sublist("Newton").sublist("Stratimikos Linear Solver").isSublist("Stratimikos")) {
    return &noxParams.sublist("Direction").sublist("Newton").sublist("Stratimikos Linear Solver").sublist("Stratimikos");
  }
  return nullptr;
}

// Vector in the residual space equal to 'value' on the rows of the (weak) Dirichlet
// conditions, and to zero elsewhere
Teuchos::RCP<Thyra_Vector>
buildDirichletRowsVector (const Albany::Application& app, const double value)
{
  const auto problem = app.getProblem();
  const auto disc    = app.getDiscretization();

  auto v = Thyra::createMember(app.getVectorSpace());
  v->assign(0.0);
  auto v_data = Albany::getNonconstLocalData(v);

  const auto& sol_dof_mgr = disc->getDOFManager();
  const auto& sol_elem_dof_lids = sol_dof_mgr->elem_dof_lids().host();
  const auto& nodeSets = disc->getNodeSets();
  const auto nodeSetIDs = problem->getNodeSetIDs();
  const auto offsets = problem->getOffsets();
  for (size_t ns=0; ns<nodeSetIDs.size() && ns<static_cast<size_t>(offsets.size()); ++ns) {
    const auto it = nodeSets.find(nodeSetIDs[ns]);
    if (it==nodeSets.end()) {
      continue;
    }
    for (const int eq : offsets[ns]) {
      const auto& eq_offsets = sol_dof_mgr->getGIDFieldOffsets(eq);
      for (const auto& ep : it->second) {
        const int ielem = ep.first;
        const int pos   = ep.second;
        v_data[sol_elem_dof_lids(ielem,eq_offsets[pos])] = value;
      }
    }
  }
  return v;
}

}  // namespace

namespace Albany
{

SolverFactory::
SolverFactory(const std::string&                      inputFile,
              const Teuchos::RCP<const Teuchos_Comm>& comm)
 : m_out(Teuchos::VerboseObjectBase::getDefaultOStream())
{
  // Set up application parameters: read and broadcast XML file, and set
  // defaults
  // Teuchos::RCP<Teuchos::ParameterList> input_
  auto appParams = Teuchos::createParameterList("Albany Parameters");

  std::string const input_extension = getFileExtension(inputFile);

  if (input_extension == "yaml" || input_extension == "yml") {
    Teuchos::updateParametersFromYamlFileAndBroadcast(
        inputFile, appParams.ptr(), *comm);
  } else {
    Teuchos::updateParametersFromXmlFileAndBroadcast(
        inputFile, appParams.ptr(), *comm);
  }

  setup(appParams,comm);
}

SolverFactory::
SolverFactory(const Teuchos::RCP<Teuchos::ParameterList>& appParams,
              const Teuchos::RCP<const Teuchos_Comm>&     comm)
 : m_out(Teuchos::VerboseObjectBase::getDefaultOStream())
{
  setup (appParams,comm);
}

void SolverFactory::
setup(const Teuchos::RCP<Teuchos::ParameterList>& appParams,
      const Teuchos::RCP<const Teuchos_Comm>&     comm)
{
  std::string solution_method =
      appParams->sublist("Problem").get("Solution Method", "Steady");

  //Initialize "Number Of Parameters" to zero if the "Parameters" sublist is not present
  if(!appParams->sublist("Problem").isSublist("Parameters"))
     appParams->sublist("Problem").sublist("Parameters").set("Number Of Parameters", 0);
  
  //Initialize "Number Of Responses" to zero if the "Responses" sublist is not present
  if(!appParams->sublist("Problem").isSublist("Response Functions"))
     appParams->sublist("Problem").sublist("Response Functions").set("Number Of Responses", 0);

  Teuchos::RCP<Teuchos::ParameterList> defaultSolverParams = Teuchos::rcp(new Teuchos::ParameterList());
  setSolverParamDefaults(defaultSolverParams.get(), comm->getRank());
  appParams->setParametersNotAlreadySet(*defaultSolverParams);

  appParams->validateParametersAndSetDefaults(*getValidAppParameters(), 0);
  if (appParams->isSublist("Debug Output")) {
    Teuchos::RCP<Teuchos::ParameterList> debugPL = Teuchos::rcpFromRef(appParams->sublist("Debug Output", false));
    debugPL->validateParametersAndSetDefaults(*getValidDebugParameters(), 0);
  }

  m_appParams = appParams;
}

Teuchos::RCP<Application>
SolverFactory::
createApplication (const Teuchos::RCP<const Teuchos_Comm>& appComm,
                   const Teuchos::RCP<const Thyra_Vector>& initial_guess)
{
  auto albanyApp = Teuchos::rcp(new Application(appComm, m_appParams, initial_guess));

  return albanyApp;
}

Teuchos::RCP<ModelEvaluator>
SolverFactory::createModel (const Teuchos::RCP<Application>& app,
		            const bool adjoint_model)
{
  // Validate Response list
  // TODO: may move inside individual Problem class
  const auto problemParams = Teuchos::sublist(m_appParams, "Problem");
  problemParams->sublist("Response Functions")
      .validateParameters(*getValidResponseParameters(), 0);

  return Teuchos::rcp(new ModelEvaluator(app,m_appParams,adjoint_model));
}

Teuchos::RCP<Thyra::ResponseOnlyModelEvaluatorBase<ST>>
SolverFactory::
createSolver (const Teuchos::RCP<ModelEvaluator>&     model_tmp,
              const Teuchos::RCP<ModelEvaluator>&     adjointModel_tmp,
              const bool                              forwardMode)
{
  const auto piroParams = Teuchos::sublist(m_appParams, "Piro");
  const auto stratList =  Piro::extractStratimikosParams(piroParams);

  Teuchos::RCP<Thyra::ModelEvaluator<ST>> model, adjointModel;
  if ( model_tmp->Np() > 1) {
    std::vector<int> p_indices;
    if (forwardMode) {
      p_indices.resize(model_tmp->Np());
      for(int i=0; i<model_tmp->Np(); ++i) {
        p_indices[i] = i;
      } 
    } else {
      auto analysisParams = piroParams->sublist("Analysis").isSublist("HDSA") ? 
        piroParams->sublist("Analysis").sublist("HDSA") : 
        piroParams->sublist("Analysis").sublist("ROL");
      int num_parameters = analysisParams.isParameter("Number Of Parameters") ? analysisParams.get<int>("Number Of Parameters") : model_tmp->Np();
      p_indices.resize(num_parameters);
      for(int i=0; i<num_parameters; ++i) {
        std::ostringstream ss; ss << "Parameter Vector Index " << i;
        p_indices[i] = analysisParams.get<int>(ss.str(), i);
      } 
    }
    model = Teuchos::rcp(new Piro::ProductModelEvaluator<double>(model_tmp,p_indices));
    adjointModel = adjointModel_tmp.is_null() ? Teuchos::null : Teuchos::rcp(new Piro::ProductModelEvaluator<double>(adjointModel_tmp,p_indices));
  }
  else {
    model = model_tmp;
    adjointModel = adjointModel_tmp;
  }

  const Teuchos::RCP<Teuchos::ParameterList> problemParams = Teuchos::sublist(m_appParams, "Problem");
  const std::string solutionMethod = problemParams->get("Solution Method", "Steady");
  if (solutionMethod=="Transient") {
    checkAdaptationWithSensitivities(model_tmp->getAlbanyApp(),*piroParams,*problemParams,forwardMode);
  }


  // If not explicitly specified, determine which Piro solver to use from the
  // problem parameters
  if (!piroParams->getPtr<std::string>("Solver Type")) {

    /* TODO: this should be a boolean, not a string ! */
    const std::string secondOrder = problemParams->get("Second Order", "No");
    TEUCHOS_TEST_FOR_EXCEPTION(secondOrder != "No", std::logic_error,
        "Second Order is not supported.\n");

    // Populate the Piro parameter list accordingly to inform the Piro solver
    // factory
    std::string piroSolverToken;
    if (solutionMethod == "Steady") {
      piroSolverToken = "NOX";
    } else if (solutionMethod == "Transient") {
      piroSolverToken = "Tempus";
    } else {
      // Piro cannot handle the corresponding problem
      piroSolverToken = "Unsupported";
    }

    ALBANY_ASSERT(piroSolverToken != "Unsupported",
        "Unsupported Solution Method: " << solutionMethod);

    piroParams->set("Solver Type", piroSolverToken);
  }

  if (Teuchos::is_null(stratList)) {
    *m_out << "Error: cannot locate Stratimikos solver parameters in the input "
            "file."
         << std::endl;
    *m_out << "Printing the Piro parameter list:" << std::endl;
    piroParams->print(*m_out);
    // GAH: this is an error - should be fatal
    TEUCHOS_TEST_FOR_EXCEPTION(true, std::logic_error,
        "Error: cannot locate Stratimikos solver parameters in the input file.\n")
  }

  // Explicit Tempus stepper on a problem with an algebraic constraint (a semi-explicit
  // index-1 DAE, e.g. LandIce::StokesFOThickness): expose the model to Tempus as an
  // explicit ODE for the differential dofs, solving the constraint at every stage (e.g.,
  // explicit ice thickness evolution, with the FO velocity solved from H). The monolithic
  // model cannot be used with an explicit stepper at all, since its mass matrix is singular.
  Teuchos::RCP<ExplicitODEModelEvaluator> explicitOdeModel;
  if (solutionMethod=="Transient" && piroParams->isSublist("Tempus") &&
      usesExplicitTempusStepper(piroParams->sublist("Tempus")))
  {
    const auto albanyApp = model_tmp->getAlbanyApp();
    Teuchos::RCP<Thyra_Vector> algebraicMask, differentialMask;
    const bool is_dae = albanyApp->getProblem()->getDAEMasks(*albanyApp->getDiscretization(),
                                                             algebraicMask,differentialMask);
    if (is_dae) {
      TEUCHOS_TEST_FOR_EXCEPTION (Teuchos::nonnull(adjointModel), std::logic_error,
          "Error! Explicit time integration of a DAE does not support adjoint models.\n");

      auto& tempusParams = piroParams->sublist("Tempus");

      // Options: everything but the mass matrix comes from the Problem list. The mass
      // matrix options are the ones Piro uses for explicit steppers, so that they mean
      // the same thing whether or not the model is a DAE.
      auto explicitParams = Teuchos::rcp(new Teuchos::ParameterList("Explicit Time Integration"));
      if (problemParams->isSublist("Explicit Time Integration")) {
        *explicitParams = problemParams->sublist("Explicit Time Integration");
      }
      TEUCHOS_TEST_FOR_EXCEPTION (explicitParams->isParameter("Lump Mass Matrix") ||
                                  explicitParams->isParameter("Constant Mass Matrix"), std::logic_error,
          "Error! The mass matrix options of explicit time integration are read from the\n"
          "       Piro->Tempus list ('Lump Mass Matrix', 'Constant Mass Matrix'), and not\n"
          "       from Problem->Explicit Time Integration.\n");
      explicitParams->set("Lump Mass Matrix",     tempusParams.get<bool>("Lump Mass Matrix",false));
      explicitParams->set("Constant Mass Matrix", tempusParams.get<bool>("Constant Mass Matrix",false));

      // The algebraic (Newton) solve is configured as a steady solve, through Piro->NOX,
      // using its Stratimikos list if present (otherwise, the Piro->Tempus one).
      // The (consistent) mass matrix solve uses the Piro->Tempus->Stratimikos list.
      const auto noxParams = Teuchos::sublist(piroParams, "NOX");
      auto algebraicStratParams = stratList;
      if (noxParams->isSublist("Direction") &&
          noxParams->sublist("Direction").isSublist("Newton") &&
          noxParams->sublist("Direction").sublist("Newton").isSublist("Stratimikos Linear Solver") &&
          noxParams->sublist("Direction").sublist("Newton").sublist("Stratimikos Linear Solver").isSublist("Stratimikos")) {
        algebraicStratParams = Teuchos::sublist(Teuchos::sublist(Teuchos::sublist(Teuchos::sublist(
            noxParams, "Direction"), "Newton"), "Stratimikos Linear Solver"), "Stratimikos");
      }

      explicitOdeModel = Teuchos::rcp(new ExplicitODEModelEvaluator(
          model, algebraicMask, differentialMask, explicitParams, noxParams,
          buildLinearSolveStrategy(algebraicStratParams),
          buildLinearSolveStrategy(stratList)));
      model = explicitOdeModel;

      // The model already returns x_dot: Piro must not wrap it in an InvertMassMatrixDecorator
      tempusParams.set("Invert Mass Matrix", false);

      *m_out << "Note: the problem has an algebraic constraint and the Tempus stepper is explicit,\n"
             << "      so Albany::ExplicitODEModelEvaluator is used: the constraint is solved "
             << (explicitParams->isParameter("Algebraic Update") && (explicitParams->get<std::string>("Algebraic Update")=="Once Per Step")
                 ? "once per step,\n" : "at every stage,\n")
             << "      and Piro's mass matrix inversion is turned off (the model returns x_dot).\n";
    }
  }

  if (solutionMethod=="Transient" && Teuchos::is_null(explicitOdeModel) &&
      usesTempusAdjointIntegrator(*piroParams, *problemParams, forwardMode) &&
      !(piroParams->isSublist("Tempus") && usesExplicitTempusStepper(piroParams->sublist("Tempus"))))
  {
    setupTempusAdjointDAE(model_tmp->getAlbanyApp());
  }
  if (solutionMethod=="Transient") {
    checkExactTimeSeries(model_tmp->getAlbanyApp(),*piroParams);
  }

  Teuchos::RCP<Thyra_ModelEvaluator> modelWithSolve;
  Teuchos::RCP<Thyra_ModelEvaluator> adjointModelWithSolve = Teuchos::null;
  if (Teuchos::nonnull(model->get_W_factory())) {
    modelWithSolve = model;
    adjointModelWithSolve = adjointModel; 
  } else {
    // Setup linear solver
    const auto linearSolverBuilder = Teuchos::rcp(new Stratimikos::DefaultLinearSolverBuilder);
    enableMueLu(*linearSolverBuilder);
    enableFROSch(*linearSolverBuilder);
#ifdef ALBANY_TEKO
    // Note: We are not currently building Teko preconditioners through Stratimikos because this would require a block discretization
    // (i.e. a discretization that builds physically blocked Jacobians/vectors). This might be something we want to do in the future.
    // Instead, we will construct our own Teko block preconditioner for our problem of interest inside the Albany application. We'll
    // keep this here so we can use the same input schema.
    Teko::addTekoToStratimikosBuilder(*linearSolverBuilder, "Teko");
#endif
    linearSolverBuilder->setParameterList(stratList);

    const Teuchos::RCP<Thyra_LOWS_Factory> lowsFactory =
        createLinearSolveStrategy(*linearSolverBuilder);

    const auto app = model_tmp->getAlbanyApp();
    if (app->suppliesPreconditioner()) {
      app->setLinearSolverBuilder(linearSolverBuilder);
      lowsFactory->unsetPreconditionerFactory();
    }

    modelWithSolve = Teuchos::rcp(new Thyra::DefaultModelEvaluatorWithSolveFactory<ST>(model, lowsFactory));
    if (adjointModel != Teuchos::null) {
      adjointModelWithSolve = Teuchos::rcp(new Thyra::DefaultModelEvaluatorWithSolveFactory<ST>(adjointModel, lowsFactory));
    }
  }

  const auto app = model_tmp->getAlbanyApp();

  Teuchos::RCP<PiroObserver> observer;

  if (solutionMethod=="Transient") {
    auto tempusObserver = Teuchos::rcp(new PiroTempusObserver(app, modelWithSolve));
    if (Teuchos::nonnull(explicitOdeModel)) {
      tempusObserver->setExplicitODEModel(explicitOdeModel);
    }
    observer = tempusObserver;
  } else {
    observer = Teuchos::rcp(new PiroObserver(app, modelWithSolve));
  }

  Piro::SolverFactory piroFactory;
  const auto solver = piroFactory.createSolver<ST>(
       piroParams, modelWithSolve, adjointModelWithSolve, observer);

  // With an explicit stepper, Albany::ExplicitODEModelEvaluator solves for the algebraic dofs
  if (solutionMethod=="Transient" && Teuchos::is_null(explicitOdeModel)) {
    setupConsistentInitialState(app, solver, forwardMode);
  } else if (Teuchos::nonnull(explicitOdeModel) &&
             problemParams->isSublist("Consistent Initial State") &&
             getOr<bool>(problemParams->sublist("Consistent Initial State"),"Solve For Algebraic Dofs",false)) {
    *m_out << "Note: Problem->Consistent Initial State->\"Solve For Algebraic Dofs\" is not used with an explicit\n"
           << "      stepper: Albany::ExplicitODEModelEvaluator already solves for the algebraic dofs.\n";
  }

  return solver;
}

void SolverFactory::
setupConsistentInitialState (const Teuchos::RCP<Application>& app,
                             const Teuchos::RCP<Thyra::ResponseOnlyModelEvaluatorBase<ST>>& solver,
                             const bool forwardMode)
{
  // Before each forward time integration, solve the algebraic equations of a DAE for the
  // algebraic dofs of the initial state (e.g., the FO velocity for the initial thickness),
  // with the current parameters. Implicit steppers do not need it, but the adjoint
  // sensitivities of Tempus do: the last step of the adjoint integration evaluates the
  // model at the initial state (see Albany::ConsistentInitialStateSolver). Hence the
  // default: solve when the transient sensitivities come from the adjoint integrator.
  const std::string listName = "Consistent Initial State";
  const std::string solveName = "Solve For Algebraic Dofs";
  const auto problemParams = Teuchos::sublist(m_appParams, "Problem");
  const auto piroParams    = Teuchos::sublist(m_appParams, "Piro");

  Teuchos::ParameterList icParams(listName);
  if (problemParams->isSublist(listName)) {
    icParams = problemParams->sublist(listName);
    icParams.validateParameters(*getValidConsistentInitialStateParameters(), 0);
  }
  const bool requested = icParams.isParameter(solveName) && icParams.get<bool>(solveName);
  const bool solve = icParams.isParameter(solveName) ? icParams.get<bool>(solveName) :
                     usesTempusAdjointIntegrator(*piroParams, *problemParams, forwardMode);
  if (!solve) {
    return;
  }

  // The algebraic dofs of the problem. The rows of weak Dirichlet conditions are algebraic
  // equations too (see setupTempusAdjointDAE), but they are not solved for: the initial
  // condition is expected to satisfy them.
  Teuchos::RCP<Thyra_Vector> mask, differential_mask;
  const bool is_dae = app->getProblem()->getDAEMasks(*app->getDiscretization(),mask,differential_mask);
  if (!is_dae || mask.is_null() || mask->norm_inf()==0.0) {
    TEUCHOS_TEST_FOR_EXCEPTION (requested, std::logic_error,
        "Error! Problem->" << listName << "->\"" << solveName << "\" is true, but the problem\n"
        "       has no algebraic dofs (see AbstractProblem::getDAEMasks).\n");
    return;
  }

  const auto tempusSolver = Teuchos::rcp_dynamic_cast<Piro::TempusSolver<ST>>(solver);
  if (tempusSolver.is_null()) {
    TEUCHOS_TEST_FOR_EXCEPTION (requested, std::logic_error,
        "Error! Problem->" << listName << "->\"" << solveName << "\" requires the Tempus solver of Piro.\n");
    return;
  }

  // Nonlinear solver: Problem->Consistent Initial State->NOX, or else the solver of the Tempus
  // stepper (the time steps solve the same equations), or else Piro->NOX. Linear solver: the
  // Stratimikos list of that NOX list, if any, or else the Piro->Tempus one.
  Teuchos::ParameterList noxParams;
  std::string noxSource;
  const auto stepperNoxParams = piroParams->isSublist("Tempus") ?
      getTempusStepperNOXParams(piroParams->sublist("Tempus")) : nullptr;
  if (icParams.isSublist("NOX")) {
    noxParams = icParams.sublist("NOX");
    noxSource = "Problem->" + listName + "->NOX";
  } else if (stepperNoxParams!=nullptr) {
    noxParams = *stepperNoxParams;
    noxSource = "the solver of the Tempus stepper";
  } else {
    noxParams = piroParams->sublist("NOX");
    noxSource = "Piro->NOX";
  }
  const auto noxStratParams = getNOXStratimikosParams(noxParams);
  const auto stratParams = Teuchos::rcp(new Teuchos::ParameterList(
      noxStratParams!=nullptr ? *noxStratParams : *Piro::extractStratimikosParams(piroParams)));

  // The solver gets the mask of the current discretization when it builds its Newton
  // solver: at the first solve, and again if the solution space changed (mesh adaptation)
  const auto maskFunction = [app]() -> Teuchos::RCP<const Thyra_Vector> {
    Teuchos::RCP<Thyra_Vector> algebraic_mask, differential_mask;
    const bool dae = app->getProblem()->getDAEMasks(*app->getDiscretization(),algebraic_mask,differential_mask);
    TEUCHOS_TEST_FOR_EXCEPTION (!dae, std::logic_error,
        "Error! The problem stopped providing the DAE masks (AbstractProblem::getDAEMasks).\n");
    return algebraic_mask;
  };
  const auto icSolver = Teuchos::rcp(new ConsistentInitialStateSolver(
      maskFunction, noxParams, buildLinearSolveStrategy(stratParams)));
  tempusSolver->setConsistentInitialStateFunction(
      [icSolver](const Teuchos::RCP<Thyra_ModelEvaluator>& model,
                 const Thyra_InArgs& inArgs, Thyra_Vector& x0) {
        icSolver->solve(model, inArgs, x0);
      });

  *m_out << "Note: the problem is a DAE. Before each forward time integration, the algebraic dofs of the\n"
         << "      initial state are solved for with the current parameters (Problem->" << listName << "),\n"
         << "      with the nonlinear solver settings of " << noxSource << ".\n";
}

Teuchos::RCP<const Teuchos::ParameterList>
SolverFactory::getValidConsistentInitialStateParameters() const
{
  auto validPL = Teuchos::rcp(new Teuchos::ParameterList("ValidConsistentInitialStateParams"));
  validPL->set<bool>("Solve For Algebraic Dofs", false,
      "Whether to solve for the algebraic dofs of the initial state of a DAE (AbstractProblem::getDAEMasks), "
      "for the current parameters, before each forward time integration with an implicit stepper. "
      "Default: true if the transient sensitivities are computed by the adjoint integrator of Tempus.");
  validPL->sublist("NOX", false,
      "Nonlinear solver of the algebraic solve. Default: the NOX list of the solver of the Tempus "
      "stepper, or Piro->NOX if the stepper has none.");
  return validPL;
}

void SolverFactory::
checkExactTimeSeries (const Teuchos::RCP<Application>& app,
                      const Teuchos::ParameterList& piroParams) const
{
  // The times of the responses of the transient ROL analysis: the 'Response Time List' of a
  // 'Sum Over Times' response, or the final time of a 'Final Time' response
  if (not piroParams.isSublist("Analysis") or not piroParams.sublist("Analysis").isSublist("ROL")) {
    return;
  }
  const auto& rol = piroParams.sublist("Analysis").sublist("ROL");
  if (not rol.isType<std::string>("Response Type")) {
    return;
  }
  const auto type = rol.get<std::string>("Response Type");

  std::vector<double> times;
  std::string source;
  if (type=="Sum Over Times" and rol.isType<std::string>("Response Time List")) {
    std::istringstream ss(rol.get<std::string>("Response Time List"));
    for (std::string token; std::getline(ss,token,',');) {
      if (token.find_first_not_of(" \t")!=std::string::npos) {
        times.push_back(std::stod(token));
      }
    }
    source = "Piro->Analysis->ROL->Response Time List";
  } else if (type=="Final Time" and piroParams.isSublist("Tempus")) {
    const auto& tempus = piroParams.sublist("Tempus");
    const auto integrator = tempus.isType<std::string>("Integrator Name")
                          ? tempus.get<std::string>("Integrator Name") : std::string("Tempus Integrator");
    if (tempus.isSublist(integrator) and tempus.sublist(integrator).isSublist("Time Step Control")) {
      const auto& tsc = tempus.sublist(integrator).sublist("Time Step Control");
      if (tsc.isType<double>("Final Time")) {
        times.push_back(tsc.get<double>("Final Time"));
        source = "the Final Time of the Tempus integrator";
      }
    }
  }
  if (times.empty()) {
    return;
  }

  for (const auto& m : app->getDiscretization()->getTimeDependentInputManagers()) {
    m->checkExactTimes(times,source);
  }
}

void SolverFactory::
checkAdaptationWithSensitivities (const Teuchos::RCP<Application>& app,
                                  const Teuchos::ParameterList& piroParams,
                                  const Teuchos::ParameterList& problemParams,
                                  const bool forwardMode) const
{
  // A mesh adaptation changes the solution space during the time integration: the observer
  // moves the states to the new mesh (see PiroTempusObserver::observeStartTimeStep), but not
  // their sensitivities, nor the states that an adjoint integration goes back over. So a
  // transient solve with adaptation can't compute sensitivities, and can't be the forward solve
  // of an optimization, whose responses ('Sum Over Times', 'Final Time', ...) need gradients.
  // Without this check, the run fails later, or hangs, with no clear message.
  const auto disc = app->getDiscretization();
  if (disc.is_null() or not disc->adaptationEnabled()) {
    return;
  }

  std::string what;
  if (forwardMode) {
    if (getOr<bool>(problemParams,"Compute Sensitivities",false)) {
      what = "computes the sensitivities of the transient solution (Problem->Compute Sensitivities)";
    }
  } else if (piroParams.isSublist("Analysis")) {
    // Any ROL analysis of a transient problem needs gradients: with 'Transient: true' (Tempus
    // driver or ROL dynamic constraints), and also without it (reduced space, with the transient
    // sensitivities computed by the Piro Tempus solver)
    const auto& analysisParams = piroParams.sublist("Analysis");
    if (getOr<std::string>(analysisParams,"Analysis Package","")=="ROL") {
      const auto type = analysisParams.isSublist("ROL")
                      ? getOr<std::string>(analysisParams.sublist("ROL"),"Response Type","") : std::string();
      what = "is the forward solve of an optimization with ROL (Piro->Analysis->Analysis Package"
             + (type.empty() ? std::string() : ", with 'Response Type: " + type + "'") + "),\n"
             "  which needs the gradients of the responses";
    }
  }
  TEUCHOS_TEST_FOR_EXCEPTION (not what.empty(), std::logic_error,
      "Error! The transient solve has mesh adaptation (a 'Mesh Adaptivity' sublist with 'Type' other than\n"
      "  'None' in the discretization), and it " << what << ".\n"
      "  Sensitivities need the solution space to stay the same during the time integration, but an\n"
      "  adaptation changes it: the sensitivities, and the states stored for an adjoint integration,\n"
      "  are not moved to the new mesh. Turn off the mesh adaptation for this run.\n");
}

void SolverFactory::
setupTempusAdjointDAE (const Teuchos::RCP<Application>& app)
{
  // The adjoint sensitivity integrator of Tempus computes the jumps of the adjoint at the
  // response times ("Final Time", "Sum Over Times") with the mass matrix df/dx_dot. If some
  // equations do not depend on x_dot (algebraic equations), the mass matrix is singular, and
  // Tempus needs the structure of the (index-1) DAE: the vector flagging the
  // algebraic equations with 1, Tempus->Sensitivities->"Algebraic Equations Mask". The jumps
  // are then computed with df/dx on the algebraic rows and df/dx_dot on the other rows. The
  // algebraic equations are
  //  - the algebraic dofs of the problem (AbstractProblem::getDAEMasks), e.g., the velocity of
  //    the coupled velocity-thickness problem of LandIce;
  //  - the rows of the weak Dirichlet conditions, f_i = x_i - d_i(p,t), whose rows of the mass
  //    matrix are zero (with strong Dirichlet conditions, these rows keep the diagonal of the
  //    mass matrix, and the parameters entering the Dirichlet conditions are not supported).
  // Without the mask, the gradients of these responses are wrong when the response depends on
  // the algebraic unknowns, or when the parameters enter the algebraic equations (e.g.,
  // "dirichlet_field"). The model must return the true mass matrix, with zero rows on the
  // algebraic equations.
  // Note: the mask is rebuilt for every solver, since the parameter list can be used again for
  //       another solver, with another discretization (e.g., by PyAlbany).
  const std::string maskName = "Algebraic Equations Mask";
  auto& sensParams = m_appParams->sublist("Piro").sublist("Tempus").sublist("Sensitivities");
  sensParams.remove(maskName,false);

  const auto problem = app->getProblem();
  auto mask = Thyra::createMember(app->getVectorSpace());
  mask->assign(0.0);
  std::string flagged;

  // Algebraic dofs of the problem
  Teuchos::RCP<Thyra_Vector> algebraic_mask, differential_mask;
  if (problem->getDAEMasks(*app->getDiscretization(),algebraic_mask,differential_mask)) {
    mask->update(1.0,*algebraic_mask);
    flagged = "the algebraic dofs of the problem";
  }

  // Rows of the weak Dirichlet conditions
  const auto problemParams = Teuchos::sublist(m_appParams, "Problem");
  TEUCHOS_TEST_FOR_EXCEPTION (problem->useSDBCs() && hasWeakDirichletBCs(*problemParams), std::logic_error,
      "Error! The adjoint sensitivities of Tempus do not support weak and strong Dirichlet conditions\n"
      "       together (\"DBC on NS ...\" and \"SDBC on NS ...\" in Problem->Dirichlet BCs): the rows of\n"
      "       the weak ones are algebraic equations, but those of the strong ones are not.\n");
  if (problem->getNodeSetIDs().size()>0 && !problem->useSDBCs()) {
    const auto dbc_rows = buildDirichletRowsVector(*app, 1.0);
    if (dbc_rows->norm_inf()>0.0) {
      const double perturb = getOr<double>(*problemParams,"Perturb Dirichlet",0.0);
      TEUCHOS_TEST_FOR_EXCEPTION (perturb!=0.0, std::logic_error,
          "Error! Problem->\"Perturb Dirichlet\" = " << perturb << " cannot be used with the adjoint\n"
          "       sensitivities of Tempus: the rows of the Dirichlet conditions of the mass matrix\n"
          "       must be zero, since Tempus treats them as algebraic equations.\n");
      auto mask_data = Albany::getNonconstLocalData(mask);
      const auto dbc_data = Albany::getLocalData(dbc_rows.getConst());
      for (int i=0; i<static_cast<int>(mask_data.size()); ++i) {
        mask_data[i] = std::max(mask_data[i],dbc_data[i]);
      }
      flagged += flagged.empty() ? "" : " and ";
      flagged += "the rows of the weak Dirichlet conditions";
    }
  }

  if (mask->norm_inf()==0.0) {
    // An ODE: nothing to do
    return;
  }

  sensParams.set<Teuchos::RCP<const Thyra_Vector>>(maskName, mask);
  *m_out << "Note: the problem is a DAE and uses the adjoint sensitivities of Tempus: Tempus->Sensitivities->\n"
         << "      \"" << maskName << "\" flags " << flagged << ".\n";
}

void SolverFactory::
setSolverParamDefaults(Teuchos::ParameterList* appParams,
                       int            myRank)
{
  // Set the nonlinear solver method
  Teuchos::ParameterList& piroParams = appParams->sublist("Piro");
  Teuchos::ParameterList& noxParams  = piroParams.sublist("NOX");
  noxParams.set("Nonlinear Solver", "Line Search Based");

  // Set the printing parameters in the "Printing" sublist
  Teuchos::ParameterList& printParams = noxParams.sublist("Printing");
  printParams.set("MyPID", myRank);
  printParams.set("Output Precision", 3);
  printParams.set("Output Processor", 0);
  printParams.set(
      "Output Information",
      NOX::Utils::OuterIteration + NOX::Utils::OuterIterationStatusTest +
          NOX::Utils::InnerIteration + NOX::Utils::Parameters +
          NOX::Utils::Details + NOX::Utils::LinearSolverDetails +
          NOX::Utils::Warning + NOX::Utils::Error);

  // Sublist for line search
  Teuchos::ParameterList& searchParams = noxParams.sublist("Line Search");
  searchParams.set("Method", "Full Step");

  // Sublist for direction
  Teuchos::ParameterList& dirParams = noxParams.sublist("Direction");
  dirParams.set("Method", "Newton");
  Teuchos::ParameterList& newtonParams = dirParams.sublist("Newton");
  newtonParams.set("Forcing Term Method", "Constant");

  // Sublist for linear solver for the Newton method
  Teuchos::ParameterList& lsParams = newtonParams.sublist("Linear Solver");
  lsParams.set("Max Iterations", 43);
  lsParams.set("Tolerance", 1e-4);
}

Teuchos::RCP<const Teuchos::ParameterList>
SolverFactory::getValidAppParameters() const
{
  Teuchos::RCP<Teuchos::ParameterList> validPL = Teuchos::rcp(new Teuchos::ParameterList("ValidAppParams"));
  validPL->sublist("Problem", false, "Problem sublist");
  validPL->sublist("Debug Output", false, "Debug Output sublist");
  validPL->sublist("Scaling", false, "Jacobian/Residual Scaling sublist");
  validPL->sublist("Discretization", false, "Discretization sublist");
  const int maxRegression = 10;
  for (int i = 0; i < maxRegression; i++) {
    validPL->sublist(util::strint("Regression For Response", i), false, "Regression Results sublist");
  }
  validPL->sublist("Piro", false, "Piro sublist");

  return validPL;
}


Teuchos::RCP<const Teuchos::ParameterList>
SolverFactory::getValidDebugParameters() const
{
  Teuchos::RCP<Teuchos::ParameterList> validPL = Teuchos::rcp(new Teuchos::ParameterList("ValidDebugParams"));
  validPL->set<int>("Write Jacobian to MatrixMarket", 0, "Jacobian Number to Dump to MatrixMarket");
  validPL->set<int>("Compute Jacobian Condition Number", 0, "Jacobian Condition Number to Compute");
  validPL->set<int>("Write Residual to MatrixMarket", 0, "Residual Number to Dump to MatrixMarket");
  validPL->set<int>("Write Solution to MatrixMarket", 0, "Solution Number to Dump to MatrixMarket");
  validPL->set<int>("Write Jacobian to Standard Output", 0, "Jacobian Number to Dump to Standard Output");
  validPL->set<int>("Write Residual to Standard Output", 0, "Residual Number to Dump to Standard Output");
  validPL->set<int>("Derivative Check", 0, "Derivative check");
  validPL->set<int>("Write Solution to MatrixMarket", 0, "Solution Number to Dump to MatrixMarket");
  validPL->set<bool>("Write Distributed Solution and Map to MatrixMarket", false, "Flag to Write Distributed Solution and Map to MatrixMarket");
  validPL->set<bool>("Write DgDp to MatrixMarket", false, "Flag to Write DgDp to MatrixMarket");
  validPL->set<int>("Write Solution to Standard Output", 0, "Residual Number to Dump to Standard Output");
  validPL->set<bool>("Analyze Memory", false, "Flag to Analyze Memory");
  validPL->set<bool>("Report Timers", true, "Whether to report timers at the end of execution");
  validPL->set<bool>("Report Parameter Changes", true, "Whether to report changes in parameters during execution");
  validPL->set<bool>("Report MPI Info", false, "Whether to report MPI processor name and rank");
  return validPL; 
}

Teuchos::RCP<const Teuchos::ParameterList>
SolverFactory::getValidScalingParameters() const
{
  Teuchos::RCP<Teuchos::ParameterList> validPL = Teuchos::rcp(new Teuchos::ParameterList("ValidScalingParams"));
  validPL->set<double>("Scale", 0.0, "Value of Scaling to Apply to Jacobian/Residual");
  validPL->set<bool>("Scale BC Dofs", false, "Flag to Scale Jacobian/Residual Rows Corresponding to DBC Dofs");
  validPL->set<std::string>("Type", "Constant", "Scaling Type (Constant, Diagonal, AbsRowSum)");
  return validPL;
}

Teuchos::RCP<const Teuchos::ParameterList>
SolverFactory::getValidParameterParameters() const
{
  Teuchos::RCP<Teuchos::ParameterList> validPL = Teuchos::rcp(new Teuchos::ParameterList("ValidParameterParams"));
  ;

  validPL->set<int>("Number", 0);
  const int maxParameters = 100;
  for (int i = 0; i < maxParameters; i++) {
    validPL->set<std::string>(util::strint("Parameter", i), "");
  }
  return validPL;
}

Teuchos::RCP<const Teuchos::ParameterList>
SolverFactory::getValidResponseParameters() const
{
  Teuchos::RCP<Teuchos::ParameterList> validPL = Teuchos::rcp(new Teuchos::ParameterList("ValidResponseParams"));
  validPL->set<int>("Number Of Responses", 0);
  validPL->set<bool>("Observe Responses", true);
  validPL->set<int>("Responses Observation Frequency", 1);
  Teuchos::Array<unsigned int> defaultDataUnsignedInt;
  validPL->set<Teuchos::Array<unsigned int>>(
      "Relative Responses Markers",
      defaultDataUnsignedInt,
      "Array of responses for which relative change will be obtained");
  const int maxNumResponses = 50;
  for (int i = 0; i < maxNumResponses; i++)
    validPL->sublist(util::strint("Response", i), false, "Response sublist");
  return validPL;
}

} // namespace Albany
