import { useState } from 'react';
import { Send, Bot, User as UserIcon } from 'lucide-react';
import { api } from '../api/client';

interface AssistantMessage {
  role: 'user' | 'assistant';
  text: string;
  mode?: string;
  data_table?: Array<Record<string, unknown>>;
  followups?: string[];
}

const SUGGESTED_QUESTIONS = [
  'Why were deliveries delayed?',
  'Which outlet performed worst?',
  'Which orders currently have critical risk?',
  "What is tomorrow's expected demand?",
  'Which delivery zones have the highest delay rates?',
  'What are the most common causes of customer dissatisfaction?',
];

export function AssistantPage() {
  const [messages, setMessages] = useState<AssistantMessage[]>([
    {
      role: 'assistant',
      text: 'Welcome to the FoodOps AI Business Assistant. Ask any operational question — all answers are retrieved live from your tenant database and fitted ML models through controlled backend queries.',
      followups: SUGGESTED_QUESTIONS.slice(0, 4),
    },
  ]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);

  async function ask(question: string) {
    const q = question.trim();
    if (!q || loading) return;
    setMessages((prev) => [...prev, { role: 'user', text: q }]);
    setInput('');
    setLoading(true);
    try {
      const res = await api.post<{
        mode: string;
        answer: string;
        data_table: Array<Record<string, unknown>>;
        suggested_followups: string[];
      }>('/assistant/query', { query: q });

      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: res.answer,
          mode: res.mode,
          data_table: res.data_table,
          followups: res.suggested_followups,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: 'assistant', text: err instanceof Error ? err.message : 'Assistant error occurred.' },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="max-w-4xl mx-auto space-y-4">
      <div className="flex flex-wrap gap-2">
        {SUGGESTED_QUESTIONS.map((q) => (
          <button
            key={q}
            onClick={() => ask(q)}
            className="rounded-lg border border-slate-800 bg-[#0f172a] hover:border-blue-500/40 px-3 py-1.5 text-xs text-slate-300 transition"
          >
            {q}
          </button>
        ))}
      </div>

      <div className="rounded-xl border border-slate-800 bg-[#0f172a] p-5 space-y-4 min-h-[460px] max-h-[600px] overflow-y-auto">
        {messages.map((m, idx) => (
          <div key={idx} className={`flex gap-3 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            {m.role === 'assistant' && (
              <div className="h-7 w-7 rounded-lg bg-violet-600/20 border border-violet-500/30 flex items-center justify-center shrink-0">
                <Bot className="h-4 w-4 text-violet-300" />
              </div>
            )}
            <div className={`max-w-[85%] rounded-xl px-4 py-3 text-xs space-y-2 ${
              m.role === 'user'
                ? 'bg-blue-600 text-white'
                : 'bg-slate-900 border border-slate-800 text-slate-200'
            }`}>
              <div className="leading-relaxed whitespace-pre-wrap">{m.text}</div>
              {m.mode && (
                <div className="text-[10px] font-mono text-slate-500">Mode: {m.mode}</div>
              )}

              {m.data_table && m.data_table.length > 0 && (
                <div className="overflow-x-auto pt-2 border-t border-slate-800">
                  <table className="w-full text-left text-[11px] font-mono">
                    <thead>
                      <tr className="text-slate-400 border-b border-slate-800">
                        {Object.keys(m.data_table[0]).map((k) => (
                          <th key={k} className="py-1 pr-3">{k}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {m.data_table.slice(0, 6).map((row, rIdx) => (
                        <tr key={rIdx}>
                          {Object.values(row).map((val, cIdx) => (
                            <td key={cIdx} className="py-1 pr-3 text-slate-300">{String(val ?? '—')}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
            {m.role === 'user' && (
              <div className="h-7 w-7 rounded-lg bg-blue-600/20 border border-blue-500/30 flex items-center justify-center shrink-0">
                <UserIcon className="h-4 w-4 text-blue-300" />
              </div>
            )}
          </div>
        ))}
        {loading && <div className="text-xs text-slate-400">Querying tenant operations data...</div>}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          ask(input);
        }}
        className="flex gap-2"
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about delays, outlets, critical risk orders, demand forecasts, or customer dissatisfaction..."
          className="flex-1 rounded-xl border border-slate-700 bg-[#0f172a] px-4 py-2.5 text-sm text-white focus:border-blue-500 focus:outline-none"
        />
        <button
          type="submit"
          disabled={loading}
          className="rounded-xl bg-blue-600 hover:bg-blue-500 px-5 py-2.5 text-xs font-semibold text-white flex items-center gap-1.5"
        >
          <Send className="h-4 w-4" /> Send
        </button>
      </form>
    </div>
  );
}
