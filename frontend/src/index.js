import React from "react";
import ReactDOM from "react-dom/client";
import "@/index.css";
import App from "@/App";
import { Toaster } from 'sonner';

// Suppress ResizeObserver errors (harmless browser warnings)
const resizeObserverLoopError = (e) => {
  if (e.message === 'ResizeObserver loop completed with undelivered notifications.') {
    const resizeObserverErr = e;
    if (resizeObserverErr) {
      e.stopImmediatePropagation();
    }
  }
};
window.addEventListener('error', resizeObserverLoopError);

const root = ReactDOM.createRoot(document.getElementById("root"));
root.render(
  <React.StrictMode>
    <App />
    <Toaster position="top-right" richColors />
  </React.StrictMode>,
);
