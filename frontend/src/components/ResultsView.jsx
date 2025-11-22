import React from 'react';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { LineChart, Line, BarChart, Bar, Cell, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { TrendingUp, Shield, Target, Clock, Download } from 'lucide-react';

const ResultsView = ({ results }) => {
  if (!results) return null;
  
  const downloadCSV = () => {
    const headers = ['Epoch', 'Loss', 'Accuracy', 'Fairness Gap'];
    const rows = results.history.loss.map((loss, idx) => [
      idx + 1,
      loss.toFixed(6),
      results.history.accuracy[idx].toFixed(6),
      results.history.fairness_gap ? results.history.fairness_gap[idx].toFixed(6) : '0'
    ]);
    
    const csv = [
      headers.join(','),
      ...rows.map(row => row.join(','))
    ].join('\\n');
    
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${results.model_type}_training_results.csv`;
    a.click();
    window.URL.revokeObjectURL(url);
  };
  
  const downloadResults = () => {
    const data = JSON.stringify(results, null, 2);
    const blob = new Blob([data], { type: 'application/json' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${results.model_type}_full_results.json`;
    a.click();
    window.URL.revokeObjectURL(url);
  };

  const trainingData = results.history.loss.map((loss, index) => ({
    epoch: index + 1,
    loss: loss,
    accuracy: results.history.accuracy[index],
    fairness_gap: results.history.fairness_gap ? results.history.fairness_gap[index] : 0
  }));
  
  const manipulationData = [
    { condition: 'Original', accuracy: results.accuracy * 100 },
    { condition: 'Manipulated', accuracy: results.robust_accuracy * 100 },
    { condition: 'Drop', accuracy: (results.accuracy - results.robust_accuracy) * 100 }
  ];

  const metrics = [
    {
      title: 'Test Accuracy',
      value: (results.accuracy * 100).toFixed(2) + '%',
      icon: Target,
      color: 'text-blue-600',
      bgColor: 'bg-blue-100'
    },
    {
      title: 'Robust Accuracy',
      value: (results.robust_accuracy * 100).toFixed(2) + '%',
      icon: Shield,
      color: 'text-green-600',
      bgColor: 'bg-green-100'
    },
    {
      title: 'Fairness Score',
      value: (1 - results.fairness_metrics.demographic_parity_difference).toFixed(3),
      icon: TrendingUp,
      color: 'text-purple-600',
      bgColor: 'bg-purple-100'
    },
    {
      title: 'Training Time',
      value: results.training_time.toFixed(2) + 's',
      icon: Clock,
      color: 'text-orange-600',
      bgColor: 'bg-orange-100'
    }
  ];

  return (
    <div className="space-y-6">
      {/* Metrics Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {metrics.map((metric, index) => {
          const Icon = metric.icon;
          return (
            <Card key={index} className="shadow-xl border border-slate-700 bg-slate-800/90 backdrop-blur-sm">
              <CardContent className="pt-6">
                <div className="flex items-center justify-between">
                  <div>
                    <p className="text-sm text-slate-400 mb-1">{metric.title}</p>
                    <p className={`text-3xl font-bold ${metric.color}`}>{metric.value}</p>
                  </div>
                  <div className={`p-3 rounded-full ${metric.bgColor.replace('100', '900/50')}`}>
                    <Icon className={`w-6 h-6 ${metric.color.replace('600', '400')}`} />
                  </div>
                </div>
              </CardContent>
            </Card>
          );
        })}
      </div>

      {/* Training Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card className="shadow-lg border-0 bg-slate-800/90 backdrop-blur-sm">
          <CardHeader>
            <CardTitle>Accuracy Over Epochs</CardTitle>
            <CardDescription>Model accuracy during training</CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={trainingData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e0e0e0" />
                <XAxis dataKey="epoch" label={{ value: 'Epoch', position: 'insideBottom', offset: -5 }} />
                <YAxis domain={[0, 1]} label={{ value: 'Accuracy', angle: -90, position: 'insideLeft' }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="accuracy" stroke="#10b981" strokeWidth={3} dot={false} name="Accuracy" />
              </LineChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        <Card className="shadow-lg border-0 bg-slate-800/90 backdrop-blur-sm">
          <CardHeader>
            <CardTitle>Fairness Gap Over Epochs</CardTitle>
            <CardDescription>Accuracy difference between groups</CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={trainingData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e0e0e0" />
                <XAxis dataKey="epoch" label={{ value: 'Epoch', position: 'insideBottom', offset: -5 }} />
                <YAxis domain={[0, 0.5]} label={{ value: 'Fairness Gap', angle: -90, position: 'insideLeft' }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="fairness_gap" stroke="#8b5cf6" strokeWidth={3} dot={false} name="Fairness Gap" />
              </LineChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </div>

      {/* Manipulation Effect Visualization */}
      <Card className="shadow-lg border-0 bg-white/80 backdrop-blur-sm">
        <CardHeader>
          <CardTitle>Manipulation Effect Visualization</CardTitle>
          <CardDescription>Impact of strategic manipulation on model accuracy</CardDescription>
        </CardHeader>
        <CardContent>
          <ResponsiveContainer width="100%" height={350}>
            <BarChart data={manipulationData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e0e0e0" />
              <XAxis dataKey="condition" />
              <YAxis label={{ value: 'Accuracy (%)', angle: -90, position: 'insideLeft' }} />
              <Tooltip />
              <Legend />
              <Bar dataKey="accuracy" fill="#3b82f6">
                {manipulationData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={index === 0 ? '#10b981' : index === 1 ? '#f59e0b' : '#ef4444'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div className="mt-4 p-4 bg-slate-50 rounded-lg">
            <div className="grid grid-cols-3 gap-4 text-center">
              <div>
                <p className="text-sm text-slate-600">Original Accuracy</p>
                <p className="text-2xl font-bold text-green-600">{(results.accuracy * 100).toFixed(2)}%</p>
              </div>
              <div>
                <p className="text-sm text-slate-600">Under Manipulation</p>
                <p className="text-2xl font-bold text-orange-600">{(results.robust_accuracy * 100).toFixed(2)}%</p>
              </div>
              <div>
                <p className="text-sm text-slate-600">Accuracy Drop</p>
                <p className="text-2xl font-bold text-red-600">{((results.accuracy - results.robust_accuracy) * 100).toFixed(2)}%</p>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Fairness Metrics */}
      <Card className="shadow-lg border-0 bg-white/80 backdrop-blur-sm">
        <CardHeader>
          <CardTitle>Fairness Analysis</CardTitle>
          <CardDescription>Performance across protected groups</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="space-y-3">
              <h4 className="font-semibold text-slate-700">Demographic Parity</h4>
              <div className="space-y-2">
                <div className="flex justify-between text-sm">
                  <span>Positive Rate (Group 0)</span>
                  <span className="font-mono">{(results.fairness_metrics.positive_rate_group_0 * 100).toFixed(1)}%</span>
                </div>
                <div className="flex justify-between text-sm">
                  <span>Positive Rate (Group 1)</span>
                  <span className="font-mono">{(results.fairness_metrics.positive_rate_group_1 * 100).toFixed(1)}%</span>
                </div>
                <div className="flex justify-between text-sm font-semibold">
                  <span>Difference</span>
                  <span className="font-mono text-purple-600">{(results.fairness_metrics.demographic_parity_difference * 100).toFixed(1)}%</span>
                </div>
              </div>
            </div>

            <div className="space-y-3">
              <h4 className="font-semibold text-slate-700">Group Accuracy</h4>
              <div className="space-y-2">
                <div className="flex justify-between text-sm">
                  <span>Accuracy (Group 0)</span>
                  <span className="font-mono">{(results.fairness_metrics.accuracy_group_0 * 100).toFixed(1)}%</span>
                </div>
                <div className="flex justify-between text-sm">
                  <span>Accuracy (Group 1)</span>
                  <span className="font-mono">{(results.fairness_metrics.accuracy_group_1 * 100).toFixed(1)}%</span>
                </div>
                <div className="flex justify-between text-sm font-semibold">
                  <span>Difference</span>
                  <span className="font-mono text-green-600">{(Math.abs(results.fairness_metrics.accuracy_group_0 - results.fairness_metrics.accuracy_group_1) * 100).toFixed(1)}%</span>
                </div>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Model Configuration */}
      <Card className="shadow-lg border-0 bg-white/80 backdrop-blur-sm">
        <CardHeader>
          <CardTitle>Configuration</CardTitle>
          <CardDescription>Experiment parameters used</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-4 text-sm">
            <div>
              <span className="text-slate-600">Model Type:</span>
              <p className="font-semibold capitalize">{results.model_type}</p>
            </div>
            <div>
              <span className="text-slate-600">Fairness Constraint:</span>
              <p className="font-semibold capitalize">{results.config.fairness_constraint || 'None'}</p>
            </div>
            <div>
              <span className="text-slate-600">Manipulation Budget:</span>
              <p className="font-semibold">{results.config.manipulation_budget}</p>
            </div>
            <div>
              <span className="text-slate-600">Dataset Size:</span>
              <p className="font-semibold">{results.config.dataset_size}</p>
            </div>
            <div>
              <span className="text-slate-600">Inner Loop Steps:</span>
              <p className="font-semibold">{results.config.inner_loop_steps}</p>
            </div>
            <div>
              <span className="text-slate-600">Epochs:</span>
              <p className="font-semibold">{results.config.epochs}</p>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Download Results */}
      <Card className="shadow-lg border-0 bg-white/80 backdrop-blur-sm">
        <CardHeader>
          <CardTitle>Download Results</CardTitle>
          <CardDescription>Export training data and metrics</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="flex flex-wrap gap-3">
            <Button 
              onClick={downloadCSV}
              className="bg-blue-600 hover:bg-blue-700 text-white"
            >
              <Download className="w-4 h-4 mr-2" />
              Download CSV
            </Button>
            <Button 
              onClick={downloadResults}
              className="bg-indigo-600 hover:bg-indigo-700 text-white"
            >
              <Download className="w-4 h-4 mr-2" />
              Download Full Results (JSON)
            </Button>
          </div>
          <p className="text-sm text-slate-500 mt-3">
            CSV contains training history (loss, accuracy, fairness gap per epoch). JSON contains complete results including configuration and metrics.
          </p>
        </CardContent>
      </Card>
    </div>
  );
};

export default ResultsView;
