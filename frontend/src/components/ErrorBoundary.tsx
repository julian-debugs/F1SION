import { Component, ErrorInfo, ReactNode } from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';
import { Panel } from './ui/Panel';
import { ERROR_BOX, HEADING, ICON } from './detailStyles';

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  public state: State = {
    hasError: false,
    error: null,
  };

  public static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error };
  }

  public componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error('F1SION uncaught UI error:', error, errorInfo);
  }

  public render() {
    if (this.state.hasError) {
      return (
        <div className="h-screen w-screen flex items-center justify-center bg-f1-dark text-white p-6">
          <Panel strong className="max-w-md w-full p-8 text-center space-y-4">
            <div className={`h-14 w-14 ${ERROR_BOX} flex items-center justify-center mx-auto`}>
              <AlertTriangle size={ICON.lg} />
            </div>
            <h2 className={HEADING}>
              Dashboard Render Error
            </h2>
            <p className="text-body text-zinc-300 font-mono leading-relaxed bg-black/30 p-3 rounded-lg border border-white/[0.07] text-left break-all">
              {this.state.error?.message || 'An unexpected rendering error occurred.'}
            </p>
            <button
              onClick={() => {
                this.setState({ hasError: false, error: null });
                window.location.reload();
              }}
              className="w-full py-2.5 rounded-xl bg-f1-red hover:bg-f1-red-hover text-white text-body font-semibold transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-white/40 flex items-center justify-center gap-2"
            >
              <RefreshCw size={ICON.md} />
              <span>Reload Application</span>
            </button>
          </Panel>
        </div>
      );
    }

    return this.props.children;
  }
}

