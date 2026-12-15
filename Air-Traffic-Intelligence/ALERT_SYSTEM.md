# 🚨 Anomaly & Alert Monitoring System

## Overview

The Air Traffic Intelligence system includes a **real-time anomaly detection and alert monitoring** component that analyzes prediction inputs and outputs to identify unusual operational conditions and potential disruptions.

The alert system runs automatically after every prediction and displays contextual warnings, critical alerts, and informational messages directly in the UI.

---

## Alert Categories

### 🚨 **CRITICAL ALERTS** (Red)
Highest severity — immediate action recommended.

| Alert | Trigger | Implications |
|-------|---------|--------------|
| **EXTREME CONGESTION** | Taxi-out time ≥ 35 minutes | Severe runway backlog; expect cascading delays across the airport network |
| **Storm + Peak Traffic** | Storm/Rain weather + ≥12 aircraft + Peak hours (7-9 or 17-19) | Severe weather during peak operations; compound delays likely |

### ⚠️ **WARNING ALERTS** (Yellow)
Moderate severity — attention required.

| Alert | Trigger | Implications |
|-------|---------|--------------|
| **High Congestion Risk** | Taxi-out time ≥ 25 minutes | Exceeds standard operational threshold; monitor queue |
| **Multiple Stress Factors** | ≥4 of: (AC≥15, Wind≥20kt, Delay≥15min, Bad weather, Peak hours) | Cumulative operational stress; conditions are degrading |
| **Extreme Wind Speed** | Wind speed ≥ 25 knots | May trigger runway assignments/closures; affects aircraft routing |
| **High Pre-Departure Delay** | Departure delay ≥ 20 minutes | Cascading effects likely; monitor downstream operations |

### ℹ️ **INFORMATION ALERTS** (Blue)
Lower severity — situational awareness.

| Alert | Trigger | Implications |
|-------|---------|--------------|
| **Unusual Prediction Pattern** | Taxi-out time < 10 min + AC ≥ 12 | Verify input parameters; outlier scenario detected |

### ✓ **NORMAL STATUS** (Green)
No anomalies detected.

| Status | Condition |
|--------|-----------|
| **All Systems Normal** | No alerts triggered; conditions favorable | Taxi-out time within normal range; low congestion risk |

---

## Alert Display Components

### Alert Monitor Card
Located directly below the prediction display on the ATC Radar tab, the alert card shows:

- **Alert Count Badge**: Displays total critical + warning alerts (or info count if none)
- **Alert List**: Dynamically populated with all triggered alerts
- **Alert Log**: Recent alert history (up to 15 entries) with timestamps

### Alert Item Layout
Each alert displays:
- **Icon**: Visual category indicator (🚨 🟡 ℹ️ ✓)
- **Title**: Alert name
- **Message**: Detailed description with numeric values
- **Styling**: Color-coded background + border (critical/warning/info/ok)
- **Pulse Animation**: Critical alerts pulse to draw attention

---

## Anomaly Detection Logic

### Stress Factor Calculation
The system counts cumulative stress factors:
1. High aircraft count on runway (≥15)
2. Extreme wind speed (≥20 knots)
3. Significant departure delay (≥15 minutes)
4. Adverse weather (storm, rain)
5. Peak departure hours (07:00–09:00 or 17:00–19:00)

**Triggering condition**: When ≥4 factors are present simultaneously.

### Taxi-Out Time Thresholds
- **Normal**: < 15 minutes
- **Elevated**: 15–25 minutes (monitor)
- **High**: 25–35 minutes (warning)
- **Extreme**: ≥ 35 minutes (critical)

### Weather Impact Multipliers
- **Clear**: No adjustment
- **Cloudy**: Minor increase (~1.5 min base)
- **Rain**: Moderate increase (~4 min base)
- **Storm**: Severe increase (~7 min base + peak hour penalty)

---

## Usage Examples

### Example 1: Normal Morning Departure
**Inputs**: 08:00 hour, 5 aircraft, 8 kt wind, clear weather, 0 min delay

**Alert Output**:
```
✓ All Systems Normal
Conditions favorable — taxi-out time 9.8 min well within normal range (30% congestion risk).
```

### Example 2: Evening Rush with Rain
**Inputs**: 18:00 hour, 15 aircraft, 15 kt wind, rain, 10 min delay

**Alert Output**:
```
⛈️ Storm + Peak Traffic
Severe weather during peak hours with elevated aircraft count — cascading delays likely.
```

### Example 3: Extreme Congestion Scenario
**Inputs**: 17:30 hour, 20 aircraft, 22 kt wind, storm, 25 min delay  
**Predicted**: 38.5 min taxi-out time

**Alert Output**:
```
🚨 EXTREME CONGESTION
Taxi-out time predicted at 38.5 min — severe runway backlog risk.

⚡ Multiple Stress Factors
5 operational stress factors detected (high aircraft count, weather, peak hours, delays).

⛈️ Storm + Peak Traffic
Severe weather during peak hours with elevated aircraft count — cascading delays likely.
```

---

## Alert History & Logging

The alert log maintains a **rolling history** of the last 15 alerts with:
- **Timestamp**: HH:MM:SS when alert was triggered
- **Severity Tag**: CRITICAL, WARNING, INFO, or OK
- **Alert Title**: Short name of the alert
- **Color Coding**: Visual distinction by severity

### Log Display Behavior
- Visible when alerts exist
- Hidden when no alert history
- Auto-scrolls newest entries to top
- Timestamps in 24-hour format

---

## Integration with API

### Backend Prediction Flow
1. User submits prediction via UI form
2. Frontend calls `POST /predict` endpoint
3. Backend returns taxi-out time, congestion flag, probability
4. Frontend receives prediction data
5. **Alert system automatically analyzes** the prediction
6. `detectAnomalies()` evaluates inputs + outputs
7. `displayAlerts()` renders alerts in UI
8. `updateAlertLog()` records alert in history

### Fallback Mode
If the backend API is unavailable:
- Fallback calculation runs locally in browser
- Alert system still functions identically
- Same anomaly detection logic applies

---

## Configuration & Customization

### Modifying Alert Thresholds

Edit the `detectAnomalies()` function in `ui/index.html`:

```javascript
// Example: Lower extreme congestion threshold from 35 to 32 minutes
if (taxiTime >= 32) {
  alerts.push({
    level: 'critical',
    title: 'EXTREME CONGESTION',
    msg: `Taxi-out time predicted at ${taxiTime.toFixed(1)} min — severe runway backlog risk.`
  });
}
```

### Adding New Alert Types

```javascript
// Example: Add altitude ceiling alert
if (weather === 'storm' && cloud_ceiling_ft < 500) {
  alerts.push({
    level: 'critical',
    title: 'Low Ceiling - Storm Conditions',
    msg: `Cloud ceiling ${cloud_ceiling_ft}ft during storm — ILS operations recommended.`
  });
}
```

### Styling Custom Alerts

Add CSS classes in the `<style>` block:

```css
.alert-custom { background: #2a1a3a; border-color: #b366ff; }
.alert-custom .a-title { color: #b366ff; }
```

---

## Performance Considerations

- **Detection latency**: < 5 ms per prediction
- **UI rendering**: < 50 ms (HTML DOM updates)
- **Memory footprint**: ~2 KB per alert in history
- **Maximum history**: 15 entries (auto-pruned)

---

## Troubleshooting

### Alerts Not Appearing
1. Verify backend API is running (`python run.py api`)
2. Check browser console for JS errors
3. Ensure `alert-list` div exists in HTML
4. Test with `/metrics` endpoint to confirm API connectivity

### Alerts Not Updating
1. Clear browser cache (Ctrl+Shift+Delete)
2. Verify `predict()` function is called after input changes
3. Check that `displayAlerts()` and `detectAnomalies()` functions are defined
4. Confirm event listeners attached to preset buttons

### Alert Spam
1. Reduce history size from 15 to 10 in `updateAlertLog()`
2. Increase stress factor threshold from 4 to 5
3. Increase taxi-out warning threshold from 25 to 30 min

---

## Future Enhancements

Planned improvements to the alert system:

- [ ] Webhook notifications for critical alerts
- [ ] Email/SMS integration for severe conditions
- [ ] Alert acknowledgment & dismissal with notes
- [ ] Custom alert rule builder (UI-based configuration)
- [ ] Machine learning anomaly detection (beyond threshold-based)
- [ ] Integration with NOTAM (Notice to Airmen) system
- [ ] Predictive alert escalation (forecast alerts before occurrence)
- [ ] Multi-airport alert correlation
- [ ] Alert heat map showing problem areas

---

## Contact & Support

For questions, feature requests, or bug reports regarding the alert system:
- **Email**: support@air-traffic-intelligence.com
- **Issue Tracker**: [GitHub Issues](#)
- **Documentation**: See `README.md` and `DEPLOYMENT_GUIDE.md`

---

**Version**: 1.0.0  
**Status**: Production Ready ✓
