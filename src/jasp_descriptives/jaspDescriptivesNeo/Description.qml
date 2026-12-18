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
}
