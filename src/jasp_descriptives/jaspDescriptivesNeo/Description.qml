import QtQuick
import JASP.Module

Description
{
	name		: "jaspDescriptivesNeo"
	title		: qsTr("Descriptives (NEO)")
	description	: qsTr("Explore the data with tables and plots")
	version		: "0.1.0"
	author		: "JASP Team"
	maintainer	: "JASP Team <info@jasp-stats.org>"
	website		: "jasp-stats.org"
	license		: "GPL (>= 2)"
	icon		: "analysis-descriptives.svg"
	hasWrappers	: false

	Analysis
	{
		title	: qsTr("Descriptive Statistics")
		func	: "Descriptives"
	}

	Analysis
	{
		title	: qsTr("Raincloud Plots")
		func	: "raincloudPlots"
	}

	Analysis
	{
		title	: qsTr("Time Series Descriptives")
		func	: "DescriptivesTimeSeries"
	}

	Analysis
	{
		title		: qsTr("Flexplot")
		qml			: "Flexplot.qml"
		func		: "flexplot"
		preloadData	: false
	}

	Analysis
	{
		title		: qsTr("Plot Builder")
		qml			: "jaspPlotBuilder.qml"
		func		: "jaspPlotBuilder"
		preloadData	: false
	}
}
