import React, { useState } from 'react'
import axios from 'axios'
import { Activity, TrendingUp, Calendar, AlertCircle } from 'lucide-react'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ReferenceLine } from 'recharts'

export default function ProgressionTracker() {
  const [historyCount, setHistoryCount] = useState(3)
  const [loading, setLoading] = useState(false)
  const [forecast, setForecast] = useState(null)

  // Initialize with dummy worsening data
  const [historyData, setHistoryData] = useState(
    Array(3).fill({
      age: 50, bp: 80, sg: 1.020, al: 0, su: 0, rbc: 'normal', pc: 'normal',
      pcc: 'notpresent', ba: 'notpresent', bgr: 120, bu: 40, sc: 1.2,
      sod: 135, pot: 4.5, hemo: 15, pcv: 44, wbcc: 8000, rbcc: 5.2,
      htn: 'no', dm: 'no', cad: 'no', appet: 'good', pe: 'no', ane: 'no'
    }).map((base, idx) => ({ ...base, sc: base.sc + (idx * 0.3), bp: base.bp + (idx * 5) }))
  )

  const handleFieldChange = (index, field, value) => {
    const updated = [...historyData]
    updated[index] = {
      ...updated[index],
      [field]: ['age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wbcc', 'rbcc'].includes(field) 
        ? parseFloat(value) || 0 
        : value
    }
    setHistoryData(updated)
  }

  const addMonth = () => {
    setHistoryData([...historyData, { ...historyData[historyData.length - 1] }])
    setHistoryCount(prev => prev + 1)
  }

  const removeMonth = () => {
    if (historyCount > 2) {
      setHistoryData(historyData.slice(0, -1))
      setHistoryCount(prev => prev - 1)
    }
  }

  const runForecast = async () => {
    setLoading(true)
    try {
      const res = await axios.post('http://localhost:8000/api/forecast', { history: historyData })
      setForecast(res.data)
    } catch (err) {
      alert("Failed to run forecast. Ensure backend is running.")
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="max-w-6xl mx-auto">
      <div className="flex items-center gap-3 mb-6 border-b pb-2">
        <TrendingUp size={28} className="text-blue-600" />
        <h2 className="text-2xl font-bold text-slate-800">Disease Progression Forecasting</h2>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        <div className="lg:col-span-1 bg-white p-6 rounded-lg shadow-md border border-slate-200">
          <div className="flex justify-between items-center mb-4">
            <h3 className="font-bold text-slate-700 flex items-center gap-2"><Calendar size={18}/> Historical Data</h3>
            <div className="flex gap-2">
              <button onClick={removeMonth} disabled={historyCount <= 2} className="px-2 py-1 bg-slate-100 hover:bg-slate-200 rounded disabled:opacity-50">-</button>
              <button onClick={addMonth} className="px-2 py-1 bg-slate-100 hover:bg-slate-200 rounded">+</button>
            </div>
          </div>
          
          <p className="text-xs text-slate-500 mb-4">Enter past lab results chronologically (oldest to newest).</p>

          <div className="space-y-6 max-h-[600px] overflow-y-auto pr-2">
            {historyData.map((data, idx) => (
              <div key={idx} className="p-4 border border-slate-200 rounded-lg bg-slate-50 relative">
                <div className="absolute -top-3 left-3 bg-blue-100 text-blue-800 text-xs font-bold px-2 py-1 rounded">Month {idx + 1}</div>
                <div className="grid grid-cols-2 gap-3 mt-2">
                  <div>
                    <label className="block text-xs font-semibold text-slate-600">Blood Pressure</label>
                    <input type="number" value={data.bp} onChange={(e) => handleFieldChange(idx, 'bp', e.target.value)} className="w-full border p-1 rounded text-sm" />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-600">Serum Creatinine</label>
                    <input type="number" step="0.1" value={data.sc} onChange={(e) => handleFieldChange(idx, 'sc', e.target.value)} className="w-full border p-1 rounded text-sm" />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-600">Potassium</label>
                    <input type="number" step="0.1" value={data.pot} onChange={(e) => handleFieldChange(idx, 'pot', e.target.value)} className="w-full border p-1 rounded text-sm" />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-600">Albumin</label>
                    <input type="number" value={data.al} onChange={(e) => handleFieldChange(idx, 'al', e.target.value)} className="w-full border p-1 rounded text-sm" />
                  </div>
                </div>
              </div>
            ))}
          </div>

          <button onClick={runForecast} disabled={loading} className="w-full bg-blue-600 text-white p-3 rounded-lg font-bold hover:bg-blue-700 transition mt-6">
            {loading ? "Running PyTorch LSTM..." : "Generate Forecast"}
          </button>
        </div>

        <div className="lg:col-span-2">
          {forecast ? (
            <div className="bg-white p-6 rounded-lg shadow-md border border-slate-200 h-full flex flex-col">
              <h3 className="text-xl font-bold text-slate-800 mb-6">AI Trajectory Forecast</h3>
              
              <div className="grid grid-cols-2 gap-4 mb-8">
                <div className={`p-4 rounded-lg border ${forecast.future_risk_level.includes('CRITICAL') ? 'bg-red-50 border-red-200 text-red-900' : 'bg-orange-50 border-orange-200 text-orange-900'}`}>
                  <p className="text-sm font-semibold uppercase opacity-80">Predicted Future Status</p>
                  <p className="text-2xl font-black">{forecast.future_risk_level}</p>
                </div>
                <div className="p-4 rounded-lg border bg-blue-50 border-blue-200 text-blue-900">
                  <p className="text-sm font-semibold uppercase opacity-80">LSTM Recommendation</p>
                  <p className="font-medium mt-1">{forecast.recommendation}</p>
                </div>
              </div>

              <div className="flex-1 min-h-[400px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={forecast.trajectory} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="month" />
                    <YAxis domain={[0, 100]} label={{ value: 'Risk Score (%)', angle: -90, position: 'insideLeft' }} />
                    <Tooltip 
                      contentStyle={{ borderRadius: '8px', border: 'none', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)' }}
                      formatter={(value, name, props) => [
                        `${value.toFixed(1)}% ${props.payload.is_forecast ? '(Forecast)' : '(Actual)'}`, 
                        'Risk'
                      ]}
                    />
                    <Legend />
                    <ReferenceLine y={80} label="Critical Threshold" stroke="red" strokeDasharray="3 3" />
                    <Line 
                      type="monotone" 
                      dataKey="risk_score" 
                      name="Risk Trajectory"
                      stroke="#3b82f6" 
                      strokeWidth={3}
                      activeDot={{ r: 8 }} 
                      dot={(props) => {
                        const { cx, cy, payload } = props;
                        return (
                          <circle 
                            cx={cx} cy={cy} r={5} 
                            fill={payload.is_forecast ? "#f59e0b" : "#3b82f6"} 
                            stroke="white" strokeWidth={2} 
                          />
                        );
                      }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              
              <div className="mt-4 flex justify-center gap-6 text-sm text-slate-500">
                <div className="flex items-center gap-2"><span className="w-3 h-3 rounded-full bg-blue-500 inline-block"></span> Historical Data</div>
                <div className="flex items-center gap-2"><span className="w-3 h-3 rounded-full bg-orange-500 inline-block"></span> PyTorch Forecast</div>
              </div>
            </div>
          ) : (
            <div className="bg-slate-100 p-8 rounded-lg border border-slate-200 border-dashed flex flex-col items-center justify-center text-slate-500 h-full min-h-[500px]">
              <Activity size={48} className="mb-4 opacity-50" />
              <p className="text-center max-w-md">Enter patient history on the left and generate a forecast to visualize disease progression using LSTM time-series analysis.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
