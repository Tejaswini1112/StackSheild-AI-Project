import React from 'react';
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Activity, CheckCircle, XCircle, Loader2 } from 'lucide-react';

const TrainingLogs = ({ status, isTraining }) => {
  if (!status) {
    return (
      <Card className="shadow-xl border border-slate-700 bg-slate-800/90 backdrop-blur-sm">
        <CardHeader>
          <CardTitle className="text-slate-100">Training Status</CardTitle>
          <CardDescription className="text-slate-400">Waiting for training to start...</CardDescription>
        </CardHeader>
      </Card>
    );
  }

  return (
    <div className="space-y-4">
      <Card className="shadow-xl border border-slate-700 bg-slate-800/90 backdrop-blur-sm">
        <CardHeader>
          <div className="flex items-center justify-between">
            <div>
              <CardTitle className="flex items-center gap-2 text-slate-100">
                {status.status === 'running' && <Loader2 className="w-5 h-5 animate-spin text-cyan-400" />}
                {status.status === 'completed' && <CheckCircle className="w-5 h-5 text-green-400" />}
                {status.status === 'failed' && <XCircle className="w-5 h-5 text-red-400" />}
                Training Status
              </CardTitle>
              <CardDescription className="text-slate-400">Job ID: {status.job_id}</CardDescription>
            </div>
            <div className="text-right">
              <div className="text-2xl font-bold text-cyan-400">
                {status.status === 'running' ? 'In Progress' : 
                 status.status === 'completed' ? 'Completed' : 'Failed'}
              </div>
            </div>
          </div>
        </CardHeader>
        <CardContent>
          <div className="space-y-4">
            <div>
              <div className="flex justify-between text-sm mb-2">
                <span>Progress</span>
                <span className="font-mono">{status.current_epoch} / {status.total_epochs} epochs</span>
              </div>
              <Progress 
                value={(status.current_epoch / status.total_epochs) * 100} 
                className="h-3"
              />
            </div>
          </div>
        </CardContent>
      </Card>

      <Card className="shadow-xl border border-slate-700 bg-slate-800/90 backdrop-blur-sm">
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-slate-100">
            <Activity className="w-5 h-5 text-cyan-400" />
            Training Logs
          </CardTitle>
        </CardHeader>
        <CardContent>
          <ScrollArea className="h-96 w-full rounded-md border border-slate-600 bg-slate-900 p-4">
            <div className="space-y-2 font-mono text-sm">
              {status.logs && status.logs.length > 0 ? (
                status.logs.map((log, index) => (
                  <div key={index} className="text-slate-300">
                    <span className="text-cyan-500">[{new Date().toLocaleTimeString()}]</span> {log}
                  </div>
                ))
              ) : (
                <div className="text-slate-500">No logs available yet...</div>
              )}
            </div>
          </ScrollArea>
        </CardContent>
      </Card>
    </div>
  );
};

export default TrainingLogs;
