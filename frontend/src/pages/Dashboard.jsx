import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Label } from '@/components/ui/label';
import { Slider } from '@/components/ui/slider';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Progress } from '@/components/ui/progress';
import { ScrollArea } from '@/components/ui/scroll-area';
import { toast } from 'sonner';
import { Activity, TrendingUp, Shield, Zap, PlayCircle, BarChart3, Database } from 'lucide-react';
import TrainingLogs from '../components/TrainingLogs';
import ResultsView from '../components/ResultsView';
import ComparisonView from '../components/ComparisonView';

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL || 'http://localhost:8000';
const API = `${BACKEND_URL}/api`;

const Dashboard = () => {
  const [modelType, setModelType] = useState('baseline');
  const [fairnessConstraint, setFairnessConstraint] = useState('none');
  const [manipulationBudget, setManipulationBudget] = useState([1.0]);
  const [datasetSize, setDatasetSize] = useState([1000]);
  const [innerLoopSteps, setInnerLoopSteps] = useState([10]);
  const [epochs, setEpochs] = useState([100]);
  
  const [isTraining, setIsTraining] = useState(false);
  const [currentJobId, setCurrentJobId] = useState(null);
  const [trainingStatus, setTrainingStatus] = useState(null);
  const [results, setResults] = useState(null);
  const [trainedModels, setTrainedModels] = useState([]);
  
  const [activeTab, setActiveTab] = useState('configure');

  useEffect(() => {
    if (!currentJobId || !isTraining) return;

    const interval = setInterval(async () => {
      try {
        const response = await axios.get(`${API}/training-status/${currentJobId}`);
        setTrainingStatus(response.data);

        if (response.data.status === 'completed') {
          setIsTraining(false);
          toast.success('Training completed successfully!');
          fetchResults(currentJobId);
          fetchTrainedModels();
        } else if (response.data.status === 'failed') {
          setIsTraining(false);
          toast.error('Training failed. Check logs for details.');
        }
      } catch (error) {
        console.error('Error polling status:', error);
      }
    }, 2000);

    return () => clearInterval(interval);
  }, [currentJobId, isTraining]);

  const fetchResults = async (jobId) => {
    try {
      const response = await axios.get(`${API}/results/${jobId}`);
      setResults(response.data);
      setActiveTab('results');
    } catch (error) {
      console.error('Error fetching results:', error);
      toast.error('Failed to fetch results');
    }
  };

  const fetchTrainedModels = async () => {
    try {
      const response = await axios.get(`${API}/models`);
      setTrainedModels(response.data);
    } catch (error) {
      console.error('Error fetching models:', error);
    }
  };

  const handleStartTraining = async () => {
    try {
      setIsTraining(true);
      setTrainingStatus(null);
      setResults(null);

      const response = await axios.post(`${API}/train`, {
        model_type: modelType,
        fairness_constraint: fairnessConstraint,
        manipulation_budget: manipulationBudget[0],
        dataset_size: datasetSize[0],
        inner_loop_steps: innerLoopSteps[0],
        epochs: epochs[0]
      });

      setCurrentJobId(response.data.job_id);
      setActiveTab('training');
      toast.success('Training started!');
    } catch (error) {
      console.error('Error starting training:', error);
      toast.error('Failed to start training');
      setIsTraining(false);
    }
  };

  useEffect(() => {
    fetchTrainedModels();
  }, []);

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-blue-950 to-indigo-950" data-testid="dashboard-container">
      <div className="container mx-auto px-4 py-8 max-w-7xl">
        <div className="mb-8">
          <h1 className="text-6xl font-bold bg-gradient-to-r from-cyan-400 via-blue-400 to-indigo-400 bg-clip-text text-transparent mb-3" 
              style={{ fontFamily: 'Space Grotesk, sans-serif' }} data-testid="main-title">
            StackelFair
          </h1>
          <p className="text-xl text-slate-300 font-medium" data-testid="subtitle">
            Strategically Stable. Socially Fair.
          </p>
        </div>

        <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full">
          <TabsList className="grid w-full grid-cols-4 mb-6 bg-slate-800/50 backdrop-blur-sm border border-slate-700 shadow-lg" data-testid="tabs-list">
            <TabsTrigger value="configure" className="data-[state=active]:bg-cyan-600 data-[state=active]:text-white text-slate-300" data-testid="configure-tab">
              <Database className="w-4 h-4 mr-2" />
              Configure
            </TabsTrigger>
            <TabsTrigger value="training" disabled={!currentJobId} data-testid="training-tab"
                         className="data-[state=active]:bg-cyan-600 data-[state=active]:text-white text-slate-300">
              <Activity className="w-4 h-4 mr-2" />
              Training
            </TabsTrigger>
            <TabsTrigger value="results" disabled={!results} data-testid="results-tab"
                         className="data-[state=active]:bg-cyan-600 data-[state=active]:text-white text-slate-300">
              <BarChart3 className="w-4 h-4 mr-2" />
              Results
            </TabsTrigger>
            <TabsTrigger value="comparison" data-testid="comparison-tab"
                         className="data-[state=active]:bg-cyan-600 data-[state=active]:text-white text-slate-300">
              <TrendingUp className="w-4 h-4 mr-2" />
              Comparison
            </TabsTrigger>
          </TabsList>

          <TabsContent value="configure" data-testid="configure-panel">
            <Card className="shadow-xl border border-slate-700 bg-slate-800/90 backdrop-blur-sm">
              <CardHeader>
                <CardTitle className="text-2xl text-slate-100" style={{ fontFamily: 'Space Grotesk, sans-serif' }}>Experiment Configuration</CardTitle>
                <CardDescription className="text-slate-400">Configure your strategic ML experiment parameters</CardDescription>
              </CardHeader>
              <CardContent className="space-y-6">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div className="space-y-2">
                    <Label htmlFor="model-type" className="text-base font-semibold text-slate-200">Model Type</Label>
                    <Select value={modelType} onValueChange={setModelType}>
                      <SelectTrigger id="model-type" data-testid="model-type-select" className="bg-slate-700 border-slate-600 text-slate-100">
                        <SelectValue placeholder="Select model" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="baseline" data-testid="model-baseline">Baseline (Naive Classifier)</SelectItem>
                        <SelectItem value="strategic" data-testid="model-strategic">Strategic (Agent Simulation)</SelectItem>
                        <SelectItem value="stackelberg" data-testid="model-stackelberg">Stackelberg (Bilevel Optimization)</SelectItem>
                      </SelectContent>
                    </Select>
                    <p className="text-sm text-slate-400">
                      {modelType === 'baseline' && 'Logistic Regression / Small Neural Network'}
                      {modelType === 'strategic' && 'Trained with inner optimization loop'}
                      {modelType === 'stackelberg' && 'Game-theoretic equilibrium model'}
                    </p>
                  </div>

                  <div className="space-y-2">
                    <Label htmlFor="fairness" className="text-base font-semibold text-slate-200">
                      Fairness Constraint
                    </Label>
                    <Select 
                      value={fairnessConstraint} 
                      onValueChange={setFairnessConstraint}
                    >
                      <SelectTrigger id="fairness" data-testid="fairness-select" className="bg-slate-700 border-slate-600 text-slate-100">
                        <SelectValue placeholder="Select fairness" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="none" data-testid="fairness-none">None</SelectItem>
                        <SelectItem value="demographic_parity" data-testid="fairness-demographic">Demographic Parity</SelectItem>
                        <SelectItem value="equal_opportunity" data-testid="fairness-equal">Equal Opportunity</SelectItem>
                      </SelectContent>
                    </Select>
                    <p className="text-sm text-slate-400">
                      {fairnessConstraint === 'none' && 'No fairness constraints - compare how models handle fairness naturally'}
                      {fairnessConstraint === 'demographic_parity' && 'Equal positive rates across groups'}
                      {fairnessConstraint === 'equal_opportunity' && 'Equal true positive rates'}
                    </p>
                  </div>
                </div>

                <div className="space-y-6">
                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <Label className="text-base font-semibold text-slate-200">Manipulation Budget</Label>
                      <span className="text-sm font-mono bg-cyan-900/50 border border-cyan-700 text-cyan-300 px-2 py-1 rounded" data-testid="budget-value">{manipulationBudget[0].toFixed(2)}</span>
                    </div>
                    <Slider
                      value={manipulationBudget}
                      onValueChange={setManipulationBudget}
                      min={0.1}
                      max={3.0}
                      step={0.1}
                      className="w-full"
                      data-testid="budget-slider"
                    />
                    <p className="text-sm text-slate-400">Cost agents can spend to manipulate features</p>
                  </div>

                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <Label className="text-base font-semibold text-slate-200">Dataset Size</Label>
                      <span className="text-sm font-mono bg-cyan-900/50 border border-cyan-700 text-cyan-300 px-2 py-1 rounded" data-testid="dataset-value">{datasetSize[0]}</span>
                    </div>
                    <Slider
                      value={datasetSize}
                      onValueChange={setDatasetSize}
                      min={500}
                      max={3000}
                      step={100}
                      className="w-full"
                      data-testid="dataset-slider"
                    />
                  </div>

                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <Label className="text-base font-semibold text-slate-200">Inner Loop Steps</Label>
                      <span className="text-sm font-mono bg-cyan-900/50 border border-cyan-700 text-cyan-300 px-2 py-1 rounded" data-testid="inner-loop-value">{innerLoopSteps[0]}</span>
                    </div>
                    <Slider
                      value={innerLoopSteps}
                      onValueChange={setInnerLoopSteps}
                      min={5}
                      max={20}
                      step={1}
                      className="w-full"
                      data-testid="inner-loop-slider"
                    />
                    <p className="text-sm text-slate-400">Optimization steps for agent best-response</p>
                  </div>

                  <div className="space-y-2">
                    <div className="flex justify-between">
                      <Label className="text-base font-semibold text-slate-200">Training Epochs</Label>
                      <span className="text-sm font-mono bg-cyan-900/50 border border-cyan-700 text-cyan-300 px-2 py-1 rounded" data-testid="epochs-value">{epochs[0]}</span>
                    </div>
                    <Slider
                      value={epochs}
                      onValueChange={setEpochs}
                      min={50}
                      max={200}
                      step={10}
                      className="w-full"
                      data-testid="epochs-slider"
                    />
                  </div>
                </div>

                <Button
                  onClick={handleStartTraining}
                  disabled={isTraining}
                  className="w-full bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-700 hover:to-blue-700 text-white py-6 text-lg shadow-lg"
                  data-testid="train-button"
                >
                  <PlayCircle className="w-5 h-5 mr-2" />
                  {isTraining ? 'Training in Progress...' : 'Start Training'}
                </Button>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="training" data-testid="training-panel">
            <TrainingLogs status={trainingStatus} isTraining={isTraining} />
          </TabsContent>

          <TabsContent value="results" data-testid="results-panel">
            {results && <ResultsView results={results} />}
          </TabsContent>

          <TabsContent value="comparison" data-testid="comparison-panel">
            <ComparisonView trainedModels={trainedModels} />
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
};

export default Dashboard;
