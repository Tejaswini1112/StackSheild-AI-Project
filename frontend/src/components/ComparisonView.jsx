import React, { useState } from 'react';
import axios from 'axios';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import { toast } from 'sonner';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { GitCompare, Loader2 } from 'lucide-react';

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL || 'http://localhost:8000';
const API = `${BACKEND_URL}/api`;

const ComparisonView = ({ trainedModels }) => {
  const [selectedModels, setSelectedModels] = useState([]);
  const [comparisonData, setComparisonData] = useState(null);
  const [isLoading, setIsLoading] = useState(false);

  const handleModelToggle = (jobId) => {
    setSelectedModels(prev => 
      prev.includes(jobId) 
        ? prev.filter(id => id !== jobId)
        : [...prev, jobId]
    );
  };

  const handleCompare = async () => {
    if (selectedModels.length < 2) {
      toast.error('Please select at least 2 models to compare');
      return;
    }

    setIsLoading(true);
    try {
      const response = await axios.post(`${API}/compare-models`, selectedModels);
      setComparisonData(response.data);
      toast.success('Comparison generated successfully!');
    } catch (error) {
      console.error('Error comparing models:', error);
      toast.error('Failed to generate comparison');
    } finally {
      setIsLoading(false);
    }
  };

  const formatChartData = () => {
    if (!comparisonData) return [];
    
    return Object.entries(comparisonData.comparison_data).map(([model, data]) => ({
      model: model.charAt(0).toUpperCase() + model.slice(1),
      Accuracy: (data.accuracy * 100).toFixed(1),
      'Fairness Score': (data.fairness_score * 100).toFixed(1),
      Robustness: (data.robustness * 100).toFixed(1)
    }));
  };

  return (
    <div className="space-y-6">
      {/* Info Banner */}
      {trainedModels.length > 0 && !comparisonData && (
        <div className="bg-blue-50 border border-blue-200 rounded-lg p-4 flex items-start gap-3">
          <GitCompare className="w-5 h-5 text-blue-600 mt-0.5" />
          <div>
            <p className="font-semibold text-blue-900">Ready to Compare Models</p>
            <p className="text-sm text-blue-700">Select 2 or more trained models below and click "Compare" to see side-by-side performance charts and metrics.</p>
          </div>
        </div>
      )}

      {/* Model Selection */}
      <Card className="shadow-lg border-0 bg-slate-800/90 backdrop-blur-sm">
        <CardHeader>
          <CardTitle>Select Models to Compare</CardTitle>
          <CardDescription>Choose 2 or more trained models for comparison</CardDescription>
        </CardHeader>
        <CardContent>
          {trainedModels.length === 0 ? (
            <p className="text-slate-500 text-center py-8">No trained models available. Train some models first!</p>
          ) : (
            <div className="space-y-3">
              {trainedModels.map((model) => (
                <div key={model.job_id} className="flex items-center space-x-3 p-3 rounded-lg hover:bg-slate-50 transition-colors">
                  <Checkbox
                    id={model.job_id}
                    checked={selectedModels.includes(model.job_id)}
                    onCheckedChange={() => handleModelToggle(model.job_id)}
                  />
                  <label
                    htmlFor={model.job_id}
                    className="flex-1 cursor-pointer"
                  >
                    <div className="flex justify-between items-center">
                      <div>
                        <p className="font-semibold capitalize">{model.model_type}</p>
                        <p className="text-sm text-slate-500">Accuracy: {(model.accuracy * 100).toFixed(2)}%</p>
                      </div>
                      <div className="text-right text-sm text-slate-500">
                        <p>{new Date(model.created_at).toLocaleDateString()}</p>
                        <p>{model.training_time.toFixed(2)}s</p>
                      </div>
                    </div>
                  </label>
                </div>
              ))}
            </div>
          )}

          <Button
            onClick={handleCompare}
            disabled={selectedModels.length < 2 || isLoading}
            className="w-full mt-4 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-700 hover:to-indigo-700 text-white"
          >
            {isLoading ? (
              <>
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                Generating Comparison...
              </>
            ) : (
              <>
                <GitCompare className="w-4 h-4 mr-2" />
                Compare Selected Models
              </>
            )}
          </Button>
        </CardContent>
      </Card>

      {/* Comparison Results */}
      {comparisonData && Object.keys(comparisonData.comparison_data || {}).length > 0 && (
        <>
          {/* Performance Chart */}
          <Card className="shadow-lg border-0 bg-slate-800/90 backdrop-blur-sm">
            <CardHeader>
              <CardTitle>Performance Comparison</CardTitle>
              <CardDescription>Accuracy, fairness, and robustness metrics across models</CardDescription>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={400}>
                <BarChart data={formatChartData()}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e0e0e0" />
                  <XAxis dataKey="model" />
                  <YAxis label={{ value: 'Score (%)', angle: -90, position: 'insideLeft' }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="Accuracy" fill="#3b82f6" />
                  <Bar dataKey="Fairness Score" fill="#8b5cf6" />
                  <Bar dataKey="Robustness" fill="#10b981" />
                </BarChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>

          {/* Comparison Table */}
          <Card className="shadow-lg border-0 bg-slate-800/90 backdrop-blur-sm">
            <CardHeader>
              <CardTitle>Detailed Metrics</CardTitle>
              <CardDescription>Side-by-side comparison of all metrics</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead>
                    <tr className="border-b bg-slate-100">
                      <th className="text-left py-3 px-4 font-semibold">Model</th>
                      <th className="text-center py-3 px-4 font-semibold">Final Accuracy</th>
                      <th className="text-center py-3 px-4 font-semibold">Fairness Gap</th>
                      <th className="text-center py-3 px-4 font-semibold">Robustness</th>
                      <th className="text-center py-3 px-4 font-semibold">Training Time</th>
                      <th className="text-left py-3 px-4 font-semibold">Notes</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(comparisonData.comparison_data).map(([model, data]) => {
                      const notes = model === 'baseline' ? 'Easily manipulated, poor fairness' :
                                   model === 'strategic' ? 'Manipulation-aware, better than baseline' :
                                   'Game-theoretic equilibrium, best robustness & fairness';
                      const robustness = data.robustness < 0.7 ? 'Low' : data.robustness < 0.85 ? 'Medium' : 'High';
                      
                      return (
                        <tr key={model} className="border-b hover:bg-slate-50">
                          <td className="py-3 px-4 font-medium capitalize">{model}</td>
                          <td className="text-center py-3 px-4">{(data.accuracy * 100).toFixed(2)}%</td>
                          <td className="text-center py-3 px-4">{(data.fairness_score * 100).toFixed(2)}%</td>
                          <td className="text-center py-3 px-4">
                            <span className={`px-2 py-1 rounded text-xs font-semibold ${
                              robustness === 'High' ? 'bg-green-100 text-green-800' :
                              robustness === 'Medium' ? 'bg-yellow-100 text-yellow-800' :
                              'bg-red-100 text-red-800'
                            }`}>
                              {robustness}
                            </span>
                          </td>
                          <td className="text-center py-3 px-4">{data.training_time.toFixed(2)}s</td>
                          <td className="py-3 px-4 text-sm text-slate-600">{notes}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>

          {/* Visualizations from Backend */}
          {comparisonData.visualizations && (
            <Card className="shadow-lg border-0 bg-slate-800/90 backdrop-blur-sm">
              <CardHeader>
                <CardTitle>Training Curves Comparison</CardTitle>
              </CardHeader>
              <CardContent>
                <img 
                  src={`data:image/png;base64,${comparisonData.visualizations.training_curves}`}
                  alt="Training curves comparison"
                  className="w-full rounded-lg"
                />
              </CardContent>
            </Card>
          )}

          {comparisonData.visualizations && (
            <Card className="shadow-lg border-0 bg-slate-800/90 backdrop-blur-sm">
              <CardHeader>
                <CardTitle>Fairness Metrics Comparison</CardTitle>
              </CardHeader>
              <CardContent>
                <img 
                  src={`data:image/png;base64,${comparisonData.visualizations.fairness_comparison}`}
                  alt="Fairness comparison"
                  className="w-full rounded-lg"
                />
              </CardContent>
            </Card>
          )}
        </>
      )}
    </div>
  );
};

export default ComparisonView;
